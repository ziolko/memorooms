// JSON with object keys sorted and every scalar kept as its exact source text. Foundation writes object keys in a
// per-process random order (hashing), so byte-for-byte comparisons go through this form: same keys, same value text.
import Foundation

enum CanonicalJSON {
    static func of(_ data: Data) -> String { of(String(decoding: data, as: UTF8.self)) }

    static func of(_ text: String) -> String {
        var p = Parser(bytes: Array(text.utf8))
        let out = p.value()
        precondition(p.i == p.bytes.count, "trailing bytes in JSON")
        return out
    }

    private struct Parser {
        let bytes: [UInt8]; var i = 0
        init(bytes: [UInt8]) { self.bytes = bytes }

        mutating func value() -> String {
            switch bytes[i] {
            case UInt8(ascii: "{"):
                i += 1
                var members = [(String, String)]()
                while bytes[i] != UInt8(ascii: "}") {
                    let key = string(); expect(":"); members.append((key, value()))
                    if bytes[i] == UInt8(ascii: ",") { i += 1 }
                }
                i += 1
                return "{" + members.sorted { $0.0 < $1.0 }.map { "\($0.0):\($0.1)" }.joined(separator: ",") + "}"
            case UInt8(ascii: "["):
                i += 1
                var items = [String]()
                while bytes[i] != UInt8(ascii: "]") {
                    items.append(value())
                    if bytes[i] == UInt8(ascii: ",") { i += 1 }
                }
                i += 1
                return "[" + items.joined(separator: ",") + "]"
            case UInt8(ascii: "\""):
                return string()
            default:                                                            // number, true, false, null: raw text
                let start = i
                while i < bytes.count, !",]}".utf8.contains(bytes[i]) { i += 1 }
                return String(decoding: bytes[start..<i], as: UTF8.self)
            }
        }

        /// A string literal with its quotes and escapes as written.
        mutating func string() -> String {
            let start = i; i += 1
            while bytes[i] != UInt8(ascii: "\"") { i += bytes[i] == UInt8(ascii: "\\") ? 2 : 1 }
            i += 1
            return String(decoding: bytes[start..<i], as: UTF8.self)
        }

        mutating func expect(_ c: Unicode.Scalar) { precondition(bytes[i] == UInt8(ascii: c)); i += 1 }
    }
}

extension Data {
    init(hex: String) {
        var out = Data(); var it = hex.makeIterator()
        while let a = it.next(), let b = it.next() { out.append(UInt8(String([a, b]), radix: 16)!) }
        self = out
    }
    var hex: String { map { String(format: "%02x", $0) }.joined() }
}
