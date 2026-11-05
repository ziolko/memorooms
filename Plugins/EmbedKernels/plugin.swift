// Wtyczka budowania: kernele Metal z Kernels/ (wspólne z Pythonem stage3) wbudowane w plik wykonywalny jako EmbeddedKernels.
import Foundation
import PackagePlugin

@main struct EmbedKernels: BuildToolPlugin {
    func createBuildCommands(context: PluginContext, target: Target) throws -> [Command] {
        let dir = context.package.directoryURL.appendingPathComponent("Kernels")
        let ins = ["project", "raster", "util"].map { dir.appendingPathComponent("\($0).metal") }
        let out = context.pluginWorkDirectoryURL.appendingPathComponent("EmbeddedKernels.swift")
        return [.buildCommand(displayName: "Wbudowanie kerneli Metal", executable: try context.tool(named: "embed-kernels").url,
                              arguments: [out.path] + ins.map { $0.path }, inputFiles: ins, outputFiles: [out])]
    }
}
