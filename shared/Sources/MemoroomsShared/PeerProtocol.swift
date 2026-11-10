// Peer protocol v1 between the iPhone app (sender) and the Mac app (receiver), one TCP connection per session, found over Bonjour.
// Message: 4-byte big-endian header length, JSON header {v, session, name, size}, then `size` bytes of content.
// Reply to every message: 4-byte big-endian length + JSON {ok, photos, state, stage, lines}.
// Special names: "status" (state query, size 0) and "done" (end of session); any other name is a file.
// Only the bytes are shared here; Network.framework connections stay in the apps.
import Foundation

public enum PeerProtocol {
    /// Bonjour service type (also listed in NSBonjourServices of the iPhone app, ios/project.yml).
    public static let service = "_memorooms._tcp"
    public static let version = 1
    /// Message names with a meaning of their own (size 0).
    public static let statusName = "status", doneName = "done"
    /// Accepted lengths (exclusive upper bounds): header on the Mac, reply on the iPhone.
    public static let maxHeaderLength = 1 << 16, maxReplyLength = 1 << 20

    public struct Header: Codable, Sendable, Equatable {
        public let v: Int; public let session: String; public let name: String; public let size: Int
        public init(v: Int = PeerProtocol.version, session: String, name: String, size: Int) {
            self.v = v; self.session = session; self.name = name; self.size = size
        }
    }

    /// Status after each message, the same shape for all receivers. The iPhone reads only state, stage and lines.
    public struct Reply: Codable, Sendable, Equatable {
        public let ok: Bool; public let photos: Int; public let state: String; public let stage: String; public let lines: [String]
        public init(ok: Bool = true, photos: Int, state: String, stage: String, lines: [String] = []) {
            self.ok = ok; self.photos = photos; self.state = state; self.stage = stage; self.lines = lines
        }
        enum CodingKeys: String, CodingKey { case ok, photos, state, stage, lines }
        /// ok and photos may be missing (the iPhone never required them).
        public init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            ok = try c.decodeIfPresent(Bool.self, forKey: .ok) ?? true
            photos = try c.decodeIfPresent(Int.self, forKey: .photos) ?? 0
            state = try c.decode(String.self, forKey: .state)
            stage = try c.decode(String.self, forKey: .stage)
            lines = try c.decode([String].self, forKey: .lines)
        }
    }

    /// 4-byte big-endian length followed by `json`.
    public static func framed(_ json: Data) -> Data {
        var out = withUnsafeBytes(of: UInt32(json.count).bigEndian) { Data($0) }
        out.append(json)
        return out
    }

    /// Length from the 4-byte big-endian prefix (works on Data slices).
    public static func length(_ prefix: Data) -> Int {
        prefix.prefix(4).reduce(0) { $0 << 8 | Int($1) }
    }

    /// Framed message header (the content follows separately).
    public static func header(session: String, name: String, size: Int) -> Data {
        let json = try! JSONSerialization.data(withJSONObject: ["v": version, "session": session, "name": name, "size": size])
        return framed(json)
    }

    /// Header from its JSON; nil when malformed or of another protocol version.
    public static func decodeHeader(_ json: Data) -> Header? {
        guard let header = try? JSONDecoder().decode(Header.self, from: json), header.v == version else { return nil }
        return header
    }

    /// Framed reply.
    public static func reply(_ reply: Reply) -> Data? {
        guard let json = try? JSONEncoder().encode(reply) else { return nil }
        return framed(json)
    }

    public static func decodeReply(_ json: Data) throws -> Reply {
        try JSONDecoder().decode(Reply.self, from: json)
    }
}
