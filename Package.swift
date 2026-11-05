// swift-tools-version:6.0
// LiveSplat: od filmu do splata w jednym programie (5.11: przepisywanie stage3 krok po kroku).
import PackageDescription

let package = Package(
    name: "livesplat",
    platforms: [.macOS(.v15)],
    targets: [
        .systemLibrary(name: "CTurboJPEG", path: "Sources/CTurboJPEG"),
        .target(name: "CJpeg", path: "Sources/CJpeg", cSettings: [.unsafeFlags(["-I/opt/homebrew/opt/jpeg-turbo/include"])]),
        .executableTarget(name: "embed-kernels", path: "Sources/embed-kernels"),
        .plugin(name: "EmbedKernels", capability: .buildTool(), dependencies: ["embed-kernels"]),
        .executableTarget(name: "livesplat", dependencies: ["CTurboJPEG", "CJpeg"], path: "Sources/livesplat",
                          swiftSettings: [.unsafeFlags(["-Ounchecked"])],
                          linkerSettings: [.unsafeFlags(["/opt/homebrew/opt/jpeg-turbo/lib/libturbojpeg.a"])],
                          plugins: ["EmbedKernels"]),
    ],
    swiftLanguageModes: [.v5]
)
