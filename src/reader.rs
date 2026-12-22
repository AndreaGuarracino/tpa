use crate::binary::{
    read_header_and_tables, read_record, read_record_metadata, read_tracepoints,
    read_tracepoints_at_offset, HuffmanTables,
};
use crate::format::{CompactRecord, CompressionLayer, CompressionStrategy, StringTable, TpaHeader};
use crate::index::{build_index_all_records, build_index_per_record, IndexType, TpaIndex};
use crate::utils::read_varint;
use log::{debug, info};
use noodles::bgzf;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::num::NonZeroUsize;
use tracepoints::{ComplexityMetric, MixedRepresentation, TracepointData, TracepointType};

/// Helper: create "reader not initialized" error
#[inline]
fn err_not_initialized() -> io::Error {
    io::Error::other("Reader not properly initialized")
}

/// Helper: create "record out of bounds" error
#[inline]
fn err_out_of_bounds(record_id: u64) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        format!("Record id {} out of bounds", record_id),
    )
}

/// Helper: create "unknown name id" error
#[inline]
fn err_unknown_name_id(kind: &str, id: u64) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("Unknown {} name id: {}", kind, id),
    )
}

/// Helper: skip record header fields to reach tracepoint data
/// Skips: query_name_id, query_start, query_end, strand, target_name_id,
///        target_start, target_end, residue_matches, alignment_block_len, mapping_quality
#[inline]
fn skip_record_header<R: Read>(reader: &mut R) -> io::Result<()> {
    read_varint(reader)?; // query_name_id
    read_varint(reader)?; // query_start
    read_varint(reader)?; // query_end
    let mut buf = [0u8; 1];
    reader.read_exact(&mut buf)?; // strand
    read_varint(reader)?; // target_name_id
    read_varint(reader)?; // target_start
    read_varint(reader)?; // target_end
    read_varint(reader)?; // residue_matches
    read_varint(reader)?; // alignment_block_len
    reader.read_exact(&mut buf)?; // mapping_quality
    Ok(())
}

/// TPA reader supporting both per-record and all-records compression modes.
pub struct TpaReader {
    /// Raw file handle (used in per-record compression mode)
    file: Option<File>,
    /// BGZF reader (used in all-records mode)
    bgzf_reader: Option<bgzf::io::Reader<BufReader<File>>>,
    index: TpaIndex,
    header: TpaHeader,
    string_table: StringTable,
    /// Position of string table (raw file offset)
    string_table_pos: u64,
    /// File path for reopening when needed (all-records mode)
    tpa_path: Option<String>,
    /// BGZF section start offset (for all-records mode, 0 for per-record mode)
    bgzf_section_start: u64,
    /// File-level Huffman tables.
    huffman_tables: HuffmanTables,
}

impl TpaReader {
    fn records_start(file: &mut File, header: &TpaHeader) -> io::Result<u64> {
        let string_table_pos = file.stream_position()?;
        StringTable::skip(file, header.num_strings())?;
        let records_start = file.stream_position()?;
        file.seek(SeekFrom::Start(string_table_pos))?;
        Ok(records_start)
    }

    /// Full open: reads header, loads/builds index, prepares string table.
    /// Automatically detects compression mode based on header's all_records flag.
    pub fn new(tpa_path: &str) -> io::Result<Self> {
        let mut file = File::open(tpa_path)?;
        let (header, huffman_tables) = read_header_and_tables(&mut file)?;

        if header.all_records() {
            Self::open_all_records_mode(tpa_path, file, header, huffman_tables)
        } else {
            Self::open_per_record_mode(tpa_path, file, header, huffman_tables)
        }
    }

    /// Streaming open: reads header and string table, computes BGZF section start,
    /// but does NOT build or load the per-record index.
    /// Supports `iter_record_metadata()` and `string_table()` but NOT random access
    /// (`get_compact_record()` will fail).
    /// Use this when you only need to stream all records sequentially.
    pub fn new_streaming(tpa_path: &str) -> io::Result<Self> {
        let mut file = File::open(tpa_path)?;
        let (header, huffman_tables) = read_header_and_tables(&mut file)?;
        let string_table_pos = file.stream_position()?;

        // Read string table to advance past it
        let string_table = StringTable::read(&mut file, header.num_strings())?;

        if header.all_records() {
            // BGZF section starts right after string table
            let bgzf_section_start = file.stream_position()?;

            Ok(Self {
                file: None,
                bgzf_reader: None, // No BGZF reader needed — iter_record_metadata opens its own
                index: TpaIndex::empty(),
                header,
                string_table,
                string_table_pos,
                tpa_path: Some(tpa_path.to_string()),
                bgzf_section_start,
                huffman_tables,
            })
        } else {
            // Per-record mode: first record position is current file position
            let first_record_pos = file.stream_position()?;
            let index = TpaIndex::new_raw(vec![first_record_pos]);

            Ok(Self {
                file: Some(file),
                bgzf_reader: None,
                index,
                header,
                string_table,
                string_table_pos,
                tpa_path: Some(tpa_path.to_string()),
                bgzf_section_start: 0,
                huffman_tables,
            })
        }
    }

    /// Shallow open: reads only the header, with no tables, index, or string table.
    /// Use with standalone `read_*_tracepoints_at_offset()` functions when you have external offsets.
    pub fn new_shallow(tpa_path: &str) -> io::Result<Self> {
        let mut file = File::open(tpa_path)?;
        let header = TpaHeader::read(&mut file)?;

        Ok(Self {
            file: Some(file),
            bgzf_reader: None,
            index: TpaIndex::empty(),
            header,
            string_table: StringTable::new(),
            string_table_pos: 0,
            tpa_path: None,
            bgzf_section_start: 0,
            huffman_tables: HuffmanTables::default(),
        })
    }

    /// Random-access open: header and decoding tables only, with no `.tpa.idx` and no string table.
    /// Read records at positions from `StreamingMetadataIterator::next_with_position`
    /// with `get_compact_record_at_offset` or `get_tracepoints_at_offset`.
    pub fn new_positional(tpa_path: &str) -> io::Result<Self> {
        let mut file = File::open(tpa_path)?;
        let (header, huffman_tables) = read_header_and_tables(&mut file)?;
        let string_table_pos = file.stream_position()?;
        let (file, bgzf_reader) = if header.all_records() {
            let buf_reader = BufReader::with_capacity(131072, file);
            (None, Some(bgzf::io::Reader::new(buf_reader)))
        } else {
            (Some(file), None)
        };
        Ok(Self {
            file,
            bgzf_reader,
            index: TpaIndex::empty(),
            header,
            string_table: StringTable::new(),
            string_table_pos,
            tpa_path: Some(tpa_path.to_string()),
            bgzf_section_start: 0,
            huffman_tables,
        })
    }

    /// Open a per-record compressed TPA file
    fn open_per_record_mode(
        tpa_path: &str,
        mut file: File,
        header: TpaHeader,
        huffman_tables: HuffmanTables,
    ) -> io::Result<Self> {
        let string_table_pos = file.stream_position()?;
        let records_start = Self::records_start(&mut file, &header)?;
        let file_len = file.metadata()?.len();

        let idx_path = format!("{}.idx", tpa_path);

        let index = match TpaIndex::load(&idx_path) {
            Ok(index)
                if index.validates(
                    IndexType::RawOffset,
                    header.num_records(),
                    records_start,
                    file_len,
                ) =>
            {
                debug!("Loaded index: {}", idx_path);
                index
            }
            _ => {
                info!("Missing or invalid index, rebuilding...");
                let index = build_index_per_record(tpa_path)?;
                index.save(&idx_path)?;
                index
            }
        };

        let string_table = StringTable::new();

        Ok(Self {
            file: Some(file),
            bgzf_reader: None,
            index,
            header,
            string_table,
            string_table_pos,
            tpa_path: Some(tpa_path.to_string()),
            bgzf_section_start: 0,
            huffman_tables,
        })
    }

    /// Open an all-records mode TPA file
    fn open_all_records_mode(
        tpa_path: &str,
        mut file: File,
        header: TpaHeader,
        huffman_tables: HuffmanTables,
    ) -> io::Result<Self> {
        // String table position is current position after header
        let string_table_pos = file.stream_position()?;
        let records_start = Self::records_start(&mut file, &header)?;
        let file_len = file.metadata()?.len();

        // Load or rebuild index
        let idx_path = format!("{}.idx", tpa_path);
        let index = match TpaIndex::load(&idx_path) {
            Ok(index)
                if index.validates(
                    IndexType::VirtualPosition,
                    header.num_records(),
                    records_start,
                    file_len,
                ) =>
            {
                debug!("Loaded index: {}", idx_path);
                index
            }
            _ => {
                info!("Missing or invalid index, rebuilding...");
                drop(file);
                let index = build_index_all_records(tpa_path)?;
                index.save(&idx_path)?;
                file = File::open(tpa_path)?;
                index
            }
        };

        let bgzf_start = index.bgzf_section_start();

        // Create BGZF reader starting at records section
        file.seek(SeekFrom::Start(bgzf_start))?;
        let buf_reader = BufReader::with_capacity(131072, file);
        let bgzf_reader = bgzf::io::Reader::new(buf_reader);

        let string_table = StringTable::new();

        Ok(Self {
            file: None,
            bgzf_reader: Some(bgzf_reader),
            index,
            header,
            string_table,
            string_table_pos,
            tpa_path: Some(tpa_path.to_string()), // Need path to reopen for string table
            bgzf_section_start: bgzf_start,
            huffman_tables,
        })
    }

    /// Get number of records (from header, always available)
    pub fn num_records(&self) -> usize {
        self.header.num_records() as usize
    }

    /// Get number of records (from index — returns 0 if opened in streaming mode)
    pub fn len(&self) -> usize {
        self.index.len()
    }

    /// Check if reader is empty
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    /// Get header information
    pub fn header(&self) -> &TpaHeader {
        &self.header
    }

    /// Check if this reader is in all-records mode
    pub fn is_all_records_mode(&self) -> bool {
        self.header.all_records()
    }

    /// Get BGZF section start offset (0 for per-record mode)
    pub fn bgzf_section_start(&self) -> u64 {
        self.bgzf_section_start
    }

    /// Get string table (loads on first access if needed)
    pub fn string_table(&mut self) -> io::Result<&StringTable> {
        if self.string_table.is_empty() {
            self.load_string_table()?;
        }
        Ok(&self.string_table)
    }

    /// Load string table (call this if you need sequence names)
    pub fn load_string_table(&mut self) -> io::Result<()> {
        if !self.string_table.is_empty() {
            return Ok(());
        }

        // String table is at raw file offset (both per-record and all-records modes)
        if let Some(ref mut file) = self.file {
            // Per-record mode: use existing file handle
            file.seek(SeekFrom::Start(self.string_table_pos))?;
            self.string_table = StringTable::read(file, self.header.num_strings())?;
        } else if let Some(ref path) = self.tpa_path {
            // All-records mode: reopen file to read plain bytes
            let mut file = File::open(path)?;
            file.seek(SeekFrom::Start(self.string_table_pos))?;
            self.string_table = StringTable::read(&mut file, self.header.num_strings())?;
        }
        Ok(())
    }

    /// Get immutable reference to string table (must be loaded first with load_string_table)
    pub fn string_table_ref(&self) -> &StringTable {
        &self.string_table
    }

    /// Get compact record by ID - O(1) random access (internal, uses string IDs)
    pub fn get_compact_record(&mut self, record_id: u64) -> io::Result<CompactRecord> {
        let position = self
            .index
            .get_position(record_id)
            .ok_or_else(|| err_out_of_bounds(record_id))?;
        self.get_compact_record_at_offset(position)
    }

    /// Get compact record by file offset/virtual position (for impg compatibility)
    pub fn get_compact_record_at_offset(&mut self, position: u64) -> io::Result<CompactRecord> {
        let (first_strategy, second_strategy) = self.header.strategies()?;

        if let Some(ref mut bgzf) = self.bgzf_reader {
            // All-records mode: position is a virtual position
            let vpos = bgzf::VirtualPosition::from(position);
            bgzf.seek(vpos)?;
            read_record(
                bgzf,
                first_strategy,
                second_strategy,
                self.header.tracepoint_type,
                self.header.first_layer,
                self.header.second_layer,
                &self.huffman_tables,
            )
        } else if let Some(ref mut file) = self.file {
            // Per-record mode: position is raw file offset
            file.seek(SeekFrom::Start(position))?;
            read_record(
                file,
                first_strategy,
                second_strategy,
                self.header.tracepoint_type,
                self.header.first_layer,
                self.header.second_layer,
                &self.huffman_tables,
            )
        } else {
            Err(err_not_initialized())
        }
    }

    /// Get tracepoints by record ID
    pub fn get_tracepoints(
        &mut self,
        record_id: u64,
    ) -> io::Result<(TracepointData, ComplexityMetric, u32)> {
        let tracepoint_offset = self.get_tracepoint_offset(record_id)?;
        self.get_tracepoints_at_offset(tracepoint_offset)
    }

    /// Get tracepoint offset by record ID
    /// Returns the byte offset/virtual position where tracepoint data starts within the record
    pub fn get_tracepoint_offset(&mut self, record_id: u64) -> io::Result<u64> {
        let record_position = self
            .index
            .get_position(record_id)
            .ok_or_else(|| err_out_of_bounds(record_id))?;

        if let Some(ref mut bgzf) = self.bgzf_reader {
            // All-records mode
            let vpos = bgzf::VirtualPosition::from(record_position);
            bgzf.seek(vpos)?;
            skip_record_header(bgzf)?;
            Ok(u64::from(bgzf.virtual_position()))
        } else if let Some(ref mut file) = self.file {
            // Per-record mode
            file.seek(SeekFrom::Start(record_position))?;
            skip_record_header(file)?;
            file.stream_position()
        } else {
            Err(err_not_initialized())
        }
    }

    /// Get tracepoints by tracepoint offset/virtual position (for impg compatibility)
    /// Seeks directly to tracepoint data within a record
    pub fn get_tracepoints_at_offset(
        &mut self,
        tracepoint_position: u64,
    ) -> io::Result<(TracepointData, ComplexityMetric, u32)> {
        let tp_type = self.header.tracepoint_type;
        let complexity_metric = self.header.complexity_metric;
        let max_complexity = self.header.max_complexity;

        let (first_strategy, second_strategy) = self.header.strategies()?;

        let tracepoints = if let Some(ref mut bgzf) = self.bgzf_reader {
            // All-records mode: seek to virtual position, then read directly
            // (BGZF reader doesn't implement std::io::Seek, only bgzf::io::Seek)
            let vpos = bgzf::VirtualPosition::from(tracepoint_position);
            bgzf.seek(vpos)?;
            read_tracepoints(
                bgzf,
                tp_type,
                first_strategy,
                second_strategy,
                &self.huffman_tables,
                self.header.first_layer,
                self.header.second_layer,
            )?
        } else if let Some(ref mut file) = self.file {
            // Per-record mode
            {
                use std::io::Seek as _;
                file.seek(SeekFrom::Start(tracepoint_position))?;
                read_tracepoints(
                    file,
                    tp_type,
                    first_strategy,
                    second_strategy,
                    &self.huffman_tables,
                    self.header.first_layer,
                    self.header.second_layer,
                )?
            }
        } else {
            return Err(err_not_initialized());
        };

        Ok((tracepoints, complexity_metric, max_complexity))
    }

    /// Iterator over all compact records (sequential access, returns CompactRecord with IDs)
    pub fn iter_compact_records(&mut self) -> RecordIterator<'_> {
        RecordIterator {
            reader: self,
            current_id: 0,
        }
    }

    /// Iterator over all record metadata (header fields only, skips tracepoints+tags).
    /// Opens a fresh reader and reads sequentially — zero seeks during iteration.
    /// For all-records mode with threads > 1, uses multithreaded BGZF decompression.
    /// Much faster than iter_compact_records() when only coordinates are needed.
    pub fn iter_record_metadata(&self, threads: usize) -> io::Result<StreamingMetadataIterator> {
        let num_records = self.header.num_records();
        let tp_type = self.header.tracepoint_type;

        if num_records == 0 {
            return Ok(StreamingMetadataIterator {
                inner: StreamingReaderInner::Plain(BufReader::new(File::open("/dev/null")?), 0),
                remaining: 0,
                tp_type,
                section_start: 0,
            });
        }

        let tpa_path = self
            .tpa_path
            .as_deref()
            .ok_or_else(|| io::Error::other("File path not available for streaming iterator"))?;

        let inner = if self.is_all_records_mode() {
            let mut file = File::open(tpa_path)?;
            file.seek(SeekFrom::Start(self.bgzf_section_start))?;

            if threads > 1 {
                if let Some(nz) = NonZeroUsize::new(threads) {
                    StreamingReaderInner::MultithreadedBgzf(
                        bgzf::io::MultithreadedReader::with_worker_count(nz, file),
                    )
                } else {
                    let buf_reader = BufReader::with_capacity(131072, file);
                    StreamingReaderInner::Bgzf(bgzf::io::Reader::new(buf_reader))
                }
            } else {
                let buf_reader = BufReader::with_capacity(131072, file);
                StreamingReaderInner::Bgzf(bgzf::io::Reader::new(buf_reader))
            }
        } else {
            // Per-record mode: plain file, seek to first record
            let mut file = File::open(tpa_path)?;
            let first_pos = self
                .index
                .get_position(0)
                .ok_or_else(|| err_out_of_bounds(0))?;
            file.seek(SeekFrom::Start(first_pos))?;
            StreamingReaderInner::Plain(BufReader::with_capacity(131072, file), first_pos)
        };

        Ok(StreamingMetadataIterator {
            inner,
            remaining: num_records,
            tp_type,
            section_start: self.bgzf_section_start,
        })
    }

    /// Get a fully alignment record
    pub fn get_record(&mut self, record_id: u64) -> io::Result<AlignmentRecord> {
        // Ensure string table is loaded
        self.load_string_table()?;

        // Get the compact record (with string IDs)
        let record = self.get_compact_record(record_id)?;

        // Resolve names from string table
        let (query_name, query_len) = self
            .string_table
            .get_name_and_len(record.query_name_id)
            .ok_or_else(|| err_unknown_name_id("query", record.query_name_id))?;

        let (target_name, target_len) =
            self.string_table
                .get_name_and_len(record.target_name_id)
                .ok_or_else(|| err_unknown_name_id("target", record.target_name_id))?;

        Ok(AlignmentRecord {
            query_name: query_name.to_string(),
            query_len,
            query_start: record.query_start,
            query_end: record.query_end,
            strand: record.strand,
            target_name: target_name.to_string(),
            target_len,
            target_start: record.target_start,
            target_end: record.target_end,
            residue_matches: record.residue_matches,
            alignment_block_len: record.alignment_block_len,
            mapping_quality: record.mapping_quality,
            tracepoints: record.tracepoints,
            tags: record.tags,
        })
    }

    /// Iterator over all records (sequential access with resolved names)
    ///
    /// Each record contains actual sequence names (not IDs).
    /// Useful for parallel processing with CIGAR reconstruction.
    pub fn iter_records(&mut self) -> io::Result<AlignmentRecordIterator<'_>> {
        // Ensure string table is loaded before creating iterator
        self.load_string_table()?;
        Ok(AlignmentRecordIterator {
            reader: self,
            current_id: 0,
        })
    }
}

// ============================================================================
// STANDALONE FUNCTIONS (NO TPAREADER OVERHEAD)
// ============================================================================

/// Extract the expected payload from a decoded record, naming the site in the error.
macro_rules! expect_tracepoints {
    ($data:expr, $at:literal, $($variant:pat => $value:expr),+ $(,)?) => {
        match $data {
            $($variant => Ok($value),)+
            other => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unexpected tracepoint type at {}: {:?}", $at, other),
            )),
        }
    };
}

fn reject_file_table_strategy(
    first: CompressionStrategy,
    second: CompressionStrategy,
) -> io::Result<()> {
    if first.uses_file_table() || second.uses_file_table() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "file uses the huffman strategy: call the table-aware variant",
        ));
    }
    Ok(())
}

/// Decode one record's tracepoints at a raw file offset (per-record mode).
///
/// Covers Standard and Fastga, which share the two-stream layout. **Not FastgaNoDiff**: it stores a
/// single stream, so this misreads it (you get an error, not wrong tracepoints); use `TpaReader`.
#[inline]
pub fn read_standard_tracepoints_at_offset_with_tables<R: Read + Seek>(
    file: &mut R,
    offset: u64,
    first_strategy: CompressionStrategy,
    second_strategy: CompressionStrategy,
    tables: &HuffmanTables,
    first_layer: CompressionLayer,
    second_layer: CompressionLayer,
) -> io::Result<Vec<(usize, usize)>> {
    let data = read_tracepoints_at_offset(
        file,
        offset,
        TracepointType::Standard,
        first_strategy,
        second_strategy,
        tables,
        first_layer,
        second_layer,
    )?;
    expect_tracepoints!(data, "offset", TracepointData::Standard(tps) => tps)
}

/// Same, for a file with no file-level Huffman tables. A `huffman` file is rejected before
/// any I/O: pass its tables to [`read_standard_tracepoints_at_offset_with_tables`] instead.
#[inline]
pub fn read_standard_tracepoints_at_offset_with_strategies<R: Read + Seek>(
    file: &mut R,
    offset: u64,
    first_strategy: CompressionStrategy,
    second_strategy: CompressionStrategy,
    first_layer: CompressionLayer,
    second_layer: CompressionLayer,
) -> io::Result<Vec<(usize, usize)>> {
    reject_file_table_strategy(first_strategy, second_strategy)?;
    read_standard_tracepoints_at_offset_with_tables(
        file,
        offset,
        first_strategy,
        second_strategy,
        &HuffmanTables::default(),
        first_layer,
        second_layer,
    )
}

/// Fastest access: decode variable tracepoints directly from file at offset.
/// Requires pre-computed offset and compression strategies from header.
#[inline]
pub fn read_variable_tracepoints_at_offset<R: Read + Seek>(
    file: &mut R,
    offset: u64,
    first_strategy: CompressionStrategy,
    second_strategy: CompressionStrategy,
    first_layer: CompressionLayer,
    second_layer: CompressionLayer,
) -> io::Result<Vec<(usize, Option<usize>)>> {
    reject_file_table_strategy(first_strategy, second_strategy)?;
    let data = read_tracepoints_at_offset(
        file,
        offset,
        TracepointType::Variable,
        first_strategy,
        second_strategy,
        &HuffmanTables::default(),
        first_layer,
        second_layer,
    )?;
    expect_tracepoints!(data, "offset", TracepointData::Variable(tps) => tps)
}

/// Fastest access: decode mixed tracepoints directly from file at offset.
/// Requires pre-computed offset and compression strategies from header.
#[inline]
pub fn read_mixed_tracepoints_at_offset<R: Read + Seek>(
    file: &mut R,
    offset: u64,
    first_strategy: CompressionStrategy,
    second_strategy: CompressionStrategy,
    first_layer: CompressionLayer,
    second_layer: CompressionLayer,
) -> io::Result<Vec<MixedRepresentation>> {
    reject_file_table_strategy(first_strategy, second_strategy)?;
    let data = read_tracepoints_at_offset(
        file,
        offset,
        TracepointType::Mixed,
        first_strategy,
        second_strategy,
        &HuffmanTables::default(),
        first_layer,
        second_layer,
    )?;
    expect_tracepoints!(data, "offset", TracepointData::Mixed(items) => items)
}

// ============================================================================
// BGZF-aware standalone functions for Mode B benchmark with all-records mode
// ============================================================================

/// Decode one record's tracepoints at a BGZF virtual position (all-records mode).
///
/// Covers Standard and Fastga, which share the two-stream layout. **Not FastgaNoDiff**: it stores a
/// single stream, so this misreads it (you get an error, not wrong tracepoints); use `TpaReader`.
#[inline]
pub fn read_standard_tracepoints_at_vpos_with_tables<R: Read + Seek>(
    bgzf_reader: &mut bgzf::io::Reader<R>,
    vpos: u64,
    first_strategy: CompressionStrategy,
    second_strategy: CompressionStrategy,
    tables: &HuffmanTables,
    first_layer: CompressionLayer,
    second_layer: CompressionLayer,
) -> io::Result<Vec<(usize, usize)>> {
    bgzf_reader.seek(bgzf::VirtualPosition::from(vpos))?;
    let data = read_tracepoints(
        bgzf_reader,
        TracepointType::Standard,
        first_strategy,
        second_strategy,
        tables,
        first_layer,
        second_layer,
    )?;
    expect_tracepoints!(data, "vpos", TracepointData::Standard(tps) => tps)
}

/// Same, for a file with no file-level Huffman tables. A `huffman` file is rejected before
/// any I/O: pass its tables to [`read_standard_tracepoints_at_vpos_with_tables`] instead.
#[inline]
pub fn read_standard_tracepoints_at_vpos<R: Read + Seek>(
    bgzf_reader: &mut bgzf::io::Reader<R>,
    vpos: u64,
    first_strategy: CompressionStrategy,
    second_strategy: CompressionStrategy,
    first_layer: CompressionLayer,
    second_layer: CompressionLayer,
) -> io::Result<Vec<(usize, usize)>> {
    reject_file_table_strategy(first_strategy, second_strategy)?;
    read_standard_tracepoints_at_vpos_with_tables(
        bgzf_reader,
        vpos,
        first_strategy,
        second_strategy,
        &HuffmanTables::default(),
        first_layer,
        second_layer,
    )
}

/// Decode variable tracepoints from a BGZF reader at a virtual position.
#[inline]
pub fn read_variable_tracepoints_at_vpos<R: Read + Seek>(
    bgzf_reader: &mut bgzf::io::Reader<R>,
    vpos: u64,
    first_strategy: CompressionStrategy,
    second_strategy: CompressionStrategy,
    first_layer: CompressionLayer,
    second_layer: CompressionLayer,
) -> io::Result<Vec<(usize, Option<usize>)>> {
    reject_file_table_strategy(first_strategy, second_strategy)?;
    bgzf_reader.seek(bgzf::VirtualPosition::from(vpos))?;
    let data = read_tracepoints(
        bgzf_reader,
        TracepointType::Variable,
        first_strategy,
        second_strategy,
        &HuffmanTables::default(),
        first_layer,
        second_layer,
    )?;
    expect_tracepoints!(data, "vpos", TracepointData::Variable(tps) => tps)
}

/// Decode mixed tracepoints from a BGZF reader at a virtual position.
#[inline]
pub fn read_mixed_tracepoints_at_vpos<R: Read + Seek>(
    bgzf_reader: &mut bgzf::io::Reader<R>,
    vpos: u64,
    first_strategy: CompressionStrategy,
    second_strategy: CompressionStrategy,
    first_layer: CompressionLayer,
    second_layer: CompressionLayer,
) -> io::Result<Vec<MixedRepresentation>> {
    reject_file_table_strategy(first_strategy, second_strategy)?;
    bgzf_reader.seek(bgzf::VirtualPosition::from(vpos))?;
    let data = read_tracepoints(
        bgzf_reader,
        TracepointType::Mixed,
        first_strategy,
        second_strategy,
        &HuffmanTables::default(),
        first_layer,
        second_layer,
    )?;
    expect_tracepoints!(data, "vpos", TracepointData::Mixed(items) => items)
}

pub struct RecordIterator<'a> {
    reader: &'a mut TpaReader,
    current_id: u64,
}

impl<'a> Iterator for RecordIterator<'a> {
    type Item = io::Result<CompactRecord>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.current_id >= self.reader.len() as u64 {
            return None;
        }

        let result = self.reader.get_compact_record(self.current_id);
        self.current_id += 1;
        Some(result)
    }
}

/// Reader enum for streaming metadata iteration (owns its reader).
enum StreamingReaderInner {
    /// Per-record mode, with the file offset of the next unread byte
    Plain(BufReader<File>, u64),
    Bgzf(bgzf::io::Reader<BufReader<File>>),
    MultithreadedBgzf(bgzf::io::MultithreadedReader<File>),
}

impl Read for StreamingReaderInner {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            StreamingReaderInner::Plain(r, pos) => {
                let n = r.read(buf)?;
                *pos += n as u64;
                Ok(n)
            }
            StreamingReaderInner::Bgzf(r) => r.read(buf),
            StreamingReaderInner::MultithreadedBgzf(r) => r.read(buf),
        }
    }
}

pub struct StreamingMetadataIterator {
    inner: StreamingReaderInner,
    remaining: u64,
    tp_type: TracepointType,
    /// File offset of the BGZF section, which the BGZF readers count from
    section_start: u64,
}

impl StreamingMetadataIterator {
    /// Next record with its position: a BGZF virtual position (all-records mode) or
    /// a file offset (per-record mode), as `get_compact_record_at_offset` takes.
    pub fn next_with_position(&mut self) -> Option<io::Result<(u64, CompactRecord)>> {
        if self.remaining == 0 {
            return None;
        }
        self.remaining -= 1;
        let shift = |vpos: bgzf::VirtualPosition| u64::from(vpos) + (self.section_start << 16);
        let position = match &self.inner {
            StreamingReaderInner::Plain(_, pos) => *pos,
            StreamingReaderInner::Bgzf(r) => shift(r.virtual_position()),
            StreamingReaderInner::MultithreadedBgzf(r) => shift(r.virtual_position()),
        };
        Some(read_record_metadata(&mut self.inner, self.tp_type).map(|r| (position, r)))
    }
}

impl Iterator for StreamingMetadataIterator {
    type Item = io::Result<CompactRecord>;

    fn next(&mut self) -> Option<Self::Item> {
        self.next_with_position()
            .map(|r| r.map(|(_, record)| record))
    }
}

// ============================================================================
// ALIGNMENT RECORD
// ============================================================================

use crate::format::Tag;

/// A fully decoded alignment record with resolved sequence names
///
/// Unlike `CompactRecord` which uses string table IDs, it contains sequence names.
#[derive(Debug)]
pub struct AlignmentRecord {
    /// Query sequence name
    pub query_name: String,
    /// Query sequence length
    pub query_len: u64,
    /// Query start position (0-based)
    pub query_start: u64,
    /// Query end position
    pub query_end: u64,
    /// Strand ('+' or '-')
    pub strand: char,
    /// Target sequence name
    pub target_name: String,
    /// Target sequence length
    pub target_len: u64,
    /// Target start position (0-based)
    pub target_start: u64,
    /// Target end position
    pub target_end: u64,
    /// Number of residue matches
    pub residue_matches: u64,
    /// Alignment block length
    pub alignment_block_len: u64,
    /// Mapping quality (0-255)
    pub mapping_quality: u8,
    /// Tracepoint data (decoded, not string)
    pub tracepoints: TracepointData,
    /// Optional PAF tags
    pub tags: Vec<Tag>,
}

/// Iterator over alignment records with resolved names
pub struct AlignmentRecordIterator<'a> {
    reader: &'a mut TpaReader,
    current_id: u64,
}

impl<'a> Iterator for AlignmentRecordIterator<'a> {
    type Item = io::Result<AlignmentRecord>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.current_id >= self.reader.len() as u64 {
            return None;
        }

        let result = self.reader.get_record(self.current_id);
        self.current_id += 1;
        Some(result)
    }
}
