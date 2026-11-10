# Memorooms

You record a room with your iPhone, and the Mac turns it into a 3D place (gaussian splatting) you can walk around in.

| directory | what | build |
|---|---|---|
| `mac/` | Mac app (Swift, Metal, CoreML): the whole pipeline from a video or a folder of photos to a splat, receiving recordings from the iPhone, preview | `cd mac && ./make_app.sh` -> `mac/Memorooms.app` (development); `./release.sh` -> TestFlight / App Store |
| `ios/` | iPhone app: recording (0.5×, LiDAR, IMU) and sending straight to the Mac | `cd ios && xcodegen` + Xcode; TestFlight: `TEAM=<id> ./release.sh` |
| `shared/` | Swift package `MemoroomsShared` used by both apps: the iPhone -> Mac peer protocol (`PeerProtocol`: Bonjour type, framing, header and reply) and the recording files (`RecordingInfo` = `recording.json`, `DepthFile` = `depth.bin`, `MotionFile` = `motion.json`); tests with golden bytes of the old wire and file formats | built by both apps; tests: `shared/test.sh` (plain `swift test` works with Xcode selected; the script adds the swift-testing paths SwiftPM misses with only the Command Line Tools) |

CoreML models (`mac/models/`, ~2.4 GB with compiled copies) are not in the repository: they are produced from local weights by the `mac/convert/*.py` scripts.
Research work (Python, test data) lives separately in `~/projects/livesplat`.
