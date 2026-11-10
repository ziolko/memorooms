import Foundation
import Testing
@testable import MemoroomsShared

/// Golden messages: exactly what the apps sent before the shared package (iPhone header: JSONSerialization; Mac reply: JSONEncoder).
/// Key order is random per process, so JSON bodies compare in canonical form; the length prefix compares as bytes.
struct PeerProtocolTests {
    static let session = "ios-20261110-1312"
    static let goldenHeaders: [(name: String, size: Int, prefix: String, json: String)] = [
        ("recording.json", 39490, "0000004a", #"{"name":"recording.json","v":1,"size":39490,"session":"ios-20261110-1312"}"#),
        ("status", 0, "0000003e", #"{"v":1,"size":0,"session":"ios-20261110-1312","name":"status"}"#),
        ("done", 0, "0000003c", #"{"session":"ios-20261110-1312","size":0,"v":1,"name":"done"}"#),
        ("depth.bin", 123456789, "00000049", #"{"session":"ios-20261110-1312","name":"depth.bin","v":1,"size":123456789}"#),
    ]
    static let goldenReplies: [(reply: PeerProtocol.Reply, prefix: String, json: String)] = [
        (.init(ok: true, photos: 2, state: "receiving", stage: "Receiving on Mac Studio…", lines: []), "0000005a",
         #"{"state":"receiving","stage":"Receiving on Mac Studio…","ok":true,"photos":2,"lines":[]}"#),
        (.init(ok: true, photos: 4, state: "done", stage: "Received by Memorooms on Mac. Open the memory there to start.",
               lines: ["4 files", "Saved in /Users/x/Places/ios-1"]), "000000a6",
         #"{"state":"done","stage":"Received by Memorooms on Mac. Open the memory there to start.","ok":true,"photos":4,"lines":["4 files","Saved in \/Users\/x\/Places\/ios-1"]}"#),
    ]

    @Test func constants() {
        #expect(PeerProtocol.service == "_memorooms._tcp")
        #expect(PeerProtocol.version == 1)
        #expect(PeerProtocol.statusName == "status" && PeerProtocol.doneName == "done")
    }

    @Test func headerGoldenBytes() {
        for g in Self.goldenHeaders {
            let message = PeerProtocol.header(session: Self.session, name: g.name, size: g.size)
            #expect(message.prefix(4).hex == g.prefix)
            #expect(message.count == 4 + g.json.utf8.count)
            #expect(CanonicalJSON.of(message.dropFirst(4)) == CanonicalJSON.of(g.json))
        }
    }

    @Test func headerDecode() {
        for g in Self.goldenHeaders {
            let prefix = Data(hex: g.prefix)
            #expect(PeerProtocol.length(prefix) == g.json.utf8.count)
            #expect(PeerProtocol.decodeHeader(Data(g.json.utf8)) == .init(session: Self.session, name: g.name, size: g.size))
        }
        #expect(PeerProtocol.decodeHeader(Data(#"{"v":2,"session":"s","name":"done","size":0}"#.utf8)) == nil)
        #expect(PeerProtocol.decodeHeader(Data(#"{"v":1,"session":"s"}"#.utf8)) == nil)
    }

    @Test func replyGoldenBytes() throws {
        for g in Self.goldenReplies {
            let message = try #require(PeerProtocol.reply(g.reply))
            #expect(message.prefix(4).hex == g.prefix)
            #expect(message.count == 4 + g.json.utf8.count)
            #expect(CanonicalJSON.of(message.dropFirst(4)) == CanonicalJSON.of(g.json))
            #expect(try PeerProtocol.decodeReply(Data(g.json.utf8)) == g.reply)
        }
    }

    @Test func replyWithoutOkAndPhotos() throws {
        let reply = try PeerProtocol.decodeReply(Data(#"{"state":"done","stage":"x","lines":["a"]}"#.utf8))
        #expect(reply.state == "done" && reply.stage == "x" && reply.lines == ["a"])
    }

    @Test func framingRoundTrip() {
        for count in [0, 1, 255, 256, 65_535, 70_000] {
            let body = Data(repeating: 7, count: count)
            let message = PeerProtocol.framed(body)
            #expect(PeerProtocol.length(message.prefix(4)) == count)
            #expect(PeerProtocol.length(message.dropFirst(0).prefix(4)) == count)
            #expect(message.dropFirst(4) == body)
        }
        // slice with a non-zero start index
        let data = Data([9, 9, 0, 1, 2, 3])
        #expect(PeerProtocol.length(data.dropFirst(2)) == 0x0001_0203)
    }
}
