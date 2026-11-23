// ZIP archives as SOG uses them: a flat list of named files. Writing: stored entries (the files inside are already compressed),
// real CRC-32 and sizes in both the local headers and the central directory, no archive comment, no zip64 (every reader of SOG
// accepts that; the PlayCanvas engine also requires the end record in the last 22 bytes). Reading: the central directory, stored and
// deflate entries (archives repacked by other tools), local-header sizes ignored (some writers put zeros there), zip64 not supported.
import Compression
import Foundation

enum Zip {
    static let crcTable: [UInt32] = (0..<256).map { n -> UInt32 in
        var c = UInt32(n)
        for _ in 0..<8 { c = c & 1 != 0 ? 0xEDB88320 ^ (c >> 1) : c >> 1 }
        return c
    }
    static func crc32(_ data: Data) -> UInt32 {
        var c: UInt32 = 0xFFFFFFFF
        crcTable.withUnsafeBufferPointer { t in
            data.withUnsafeBytes { raw in for b in raw.bindMemory(to: UInt8.self) { c = t[Int((c ^ UInt32(b)) & 0xFF)] ^ (c >> 8) } }
        }
        return c ^ 0xFFFFFFFF
    }

    /// Archive of `files` (name, content) in the given order.
    static func write(_ files: [(name: String, data: Data)]) throws -> Data {
        var out = Data(), central = Data()
        func u16(_ v: Int, _ d: inout Data) { d.append(UInt8(v & 0xFF)); d.append(UInt8((v >> 8) & 0xFF)) }
        func u32(_ v: UInt32, _ d: inout Data) { for k in 0..<4 { d.append(UInt8((v >> (8 * UInt32(k))) & 0xFF)) } }
        for (name, data) in files {
            guard data.count < 0xFFFFFFFF, out.count < 0xFFFFFFFF else { throw Fail("zip: \(name) too large (no zip64)") }
            let nameBytes = Data(name.utf8), crc = crc32(data), offset = UInt32(out.count)
            u32(0x04034b50, &out); u16(20, &out); u16(0x0800, &out); u16(0, &out); u16(0, &out); u16(0x21, &out)   // UTF-8 names, stored, 1980-01-01
            u32(crc, &out); u32(UInt32(data.count), &out); u32(UInt32(data.count), &out); u16(nameBytes.count, &out); u16(0, &out)
            out.append(nameBytes); out.append(data)
            u32(0x02014b50, &central); u16(20, &central); u16(20, &central); u16(0x0800, &central); u16(0, &central); u16(0, &central); u16(0x21, &central)
            u32(crc, &central); u32(UInt32(data.count), &central); u32(UInt32(data.count), &central); u16(nameBytes.count, &central)
            u16(0, &central); u16(0, &central); u16(0, &central); u16(0, &central); u32(0, &central); u32(offset, &central)
            central.append(nameBytes)
        }
        guard out.count + central.count < 0xFFFFFFFF, files.count < 0xFFFF else { throw Fail("zip: archive too large (no zip64)") }
        let centralOffset = UInt32(out.count)
        out.append(central)
        u32(0x06054b50, &out); u16(0, &out); u16(0, &out); u16(files.count, &out); u16(files.count, &out)
        u32(UInt32(central.count), &out); u32(centralOffset, &out); u16(0, &out)
        return out
    }

    /// largest entry read (uncompressed): a hostile archive must not make the reader allocate gigabytes
    static let MAX_ENTRY = 1 << 30

    /// Entries of an archive: name -> (method, offset of the data, compressed and uncompressed size).
    struct Entry { let method: Int, offset: Int, size: Int, rawSize: Int }

    static func entries(_ zip: Data) throws -> [String: Entry] {
        func u16(_ o: Int) -> Int { Int(zip[zip.startIndex + o]) | Int(zip[zip.startIndex + o + 1]) << 8 }
        func u32(_ o: Int) -> Int { u16(o) | u16(o + 2) << 16 }
        guard zip.count >= 22 else { throw Fail("zip: too short") }
        var end = zip.count - 22                                                  // end record: last 22 bytes, or before a comment
        let lowest = max(0, zip.count - 22 - 0xFFFF)
        while end >= lowest && u32(end) != 0x06054b50 { end -= 1 }
        guard end >= lowest else { throw Fail("zip: no end of central directory") }
        let count = u16(end + 10), dirSize = u32(end + 12), dirOffset = u32(end + 16)
        guard dirOffset + dirSize <= end else { throw Fail("zip: bad central directory (zip64 is not supported)") }
        var out = [String: Entry](), o = dirOffset
        for _ in 0..<count {
            guard o + 46 <= end, u32(o) == 0x02014b50 else { throw Fail("zip: bad central directory entry") }
            let method = u16(o + 10), size = u32(o + 20), rawSize = u32(o + 24), nameLength = u16(o + 28), extra = u16(o + 30), comment = u16(o + 32)
            let local = u32(o + 42)
            guard o + 46 + nameLength <= end, local + 30 <= zip.count, u32(local) == 0x04034b50 else { throw Fail("zip: bad entry") }
            let name = String(decoding: zip[(zip.startIndex + o + 46)..<(zip.startIndex + o + 46 + nameLength)], as: UTF8.self)
            let data = local + 30 + u16(local + 26) + u16(local + 28)
            guard data + size <= zip.count else { throw Fail("zip: entry \(name) past the end") }
            out[name] = Entry(method: method, offset: data, size: size, rawSize: rawSize)
            o += 46 + nameLength + extra + comment
        }
        return out
    }

    /// Content of one entry (stored or deflate).
    static func read(_ zip: Data, _ entry: Entry, name: String) throws -> Data {
        let raw = zip[(zip.startIndex + entry.offset)..<(zip.startIndex + entry.offset + entry.size)]
        switch entry.method {
        case 0: guard entry.size <= MAX_ENTRY else { throw Fail("zip: \(name) too large") }; return Data(raw)
        case 8:
            guard entry.rawSize <= MAX_ENTRY else { throw Fail("zip: \(name) too large") }
            var out = Data(count: entry.rawSize)
            let written = out.withUnsafeMutableBytes { dst in
                raw.withUnsafeBytes { src in
                    compression_decode_buffer(dst.bindMemory(to: UInt8.self).baseAddress!, entry.rawSize,
                                              src.bindMemory(to: UInt8.self).baseAddress!, entry.size, nil, COMPRESSION_ZLIB)   // raw deflate
                }
            }
            guard written == entry.rawSize else { throw Fail("zip: \(name): deflate failed") }
            return out
        default: throw Fail("zip: \(name): unsupported compression method \(entry.method)")
        }
    }

    /// One named file of an archive.
    static func file(_ zip: Data, _ name: String) throws -> Data {
        guard let entry = try entries(zip)[name] else { throw Fail("zip: no \(name)") }
        return try read(zip, entry, name: name)
    }
}
