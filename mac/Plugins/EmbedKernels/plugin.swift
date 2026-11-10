// Build plugin: Metal kernels from Kernels/*.metal embedded in the executable as EmbeddedKernels.
import Foundation
import PackagePlugin

@main struct EmbedKernels: BuildToolPlugin {
    func createBuildCommands(context: PluginContext, target: Target) throws -> [Command] {
        let kernelsDir = context.package.directoryURL.appendingPathComponent("Kernels")
        let kernelFiles = try FileManager.default.contentsOfDirectory(atPath: kernelsDir.path).filter { $0.hasSuffix(".metal") }.sorted()
            .map { kernelsDir.appendingPathComponent($0) }
        let outputFile = context.pluginWorkDirectoryURL.appendingPathComponent("EmbeddedKernels.swift")
        let embedTool = try context.tool(named: "embed-kernels").url
        return [.buildCommand(displayName: "Embedding Metal kernels", executable: embedTool,
                              arguments: [outputFile.path] + kernelFiles.map { $0.path }, inputFiles: kernelFiles, outputFiles: [outputFile])]
    }
}
