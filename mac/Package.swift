// swift-tools-version:6.2
// Memorooms: from video to splat in one program.
import PackageDescription

let package = Package(
    name: "Memorooms",
    platforms: [.macOS(.v26)],
    dependencies: [.package(path: "../shared")],                        // MemoroomsShared: peer protocol, recording files (also used by ios/)
    targets: [
        .executableTarget(name: "embed-kernels", path: "Sources/embed-kernels"),
        .plugin(name: "EmbedKernels", capability: .buildTool(), dependencies: ["embed-kernels"]),
        .executableTarget(name: "Memorooms", dependencies: [.product(name: "MemoroomsShared", package: "shared")], path: "Sources/Memorooms",
                          swiftSettings: [.unsafeFlags(["-Ounchecked", "-Xcc", "-DACCELERATE_NEW_LAPACK"])],   // current Accelerate BLAS/LAPACK headers
                          plugins: ["EmbedKernels"]),
    ],
    swiftLanguageModes: [.v5]
)
