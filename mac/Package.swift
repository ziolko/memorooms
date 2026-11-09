// swift-tools-version:6.2
// LiveSplat: od filmu do splata w jednym programie (5.11: przepisywanie stage3 krok po kroku).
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
