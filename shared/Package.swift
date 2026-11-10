// swift-tools-version:6.2
// Memorooms shared: what the iPhone app and the Mac app must agree on (peer protocol, recording files).
import PackageDescription

let package = Package(
    name: "MemoroomsShared",
    platforms: [.iOS(.v17), .macOS(.v26)],
    products: [.library(name: "MemoroomsShared", targets: ["MemoroomsShared"])],
    targets: [
        .target(name: "MemoroomsShared"),
        .testTarget(name: "MemoroomsSharedTests", dependencies: ["MemoroomsShared"], resources: [.copy("Resources")]),
    ]
)
