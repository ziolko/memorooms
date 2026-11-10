// swift-tools-version:6.2
// LiveSplat: from video to splat in one program.
import PackageDescription

let package = Package(
    name: "livesplat",
    platforms: [.macOS(.v26)],
    targets: [
        .executableTarget(name: "embed-kernels", path: "Sources/embed-kernels"),
        .plugin(name: "EmbedKernels", capability: .buildTool(), dependencies: ["embed-kernels"]),
        .executableTarget(name: "livesplat", path: "Sources/livesplat",
                          swiftSettings: [.unsafeFlags(["-Ounchecked"])],
                          plugins: ["EmbedKernels"]),
    ],
    swiftLanguageModes: [.v5]
)
