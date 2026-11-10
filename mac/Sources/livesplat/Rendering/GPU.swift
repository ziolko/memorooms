// Metal: device, queue, kernel libraries compiled from source at runtime (without the `metal` tool from Xcode),
// buffers shared with the CPU (unified memory) and dispatching one-dimensional kernels.
import Foundation
import Metal

final class GPU {
    static let shared = GPU()
    let dev: MTLDevice, q: MTLCommandQueue
    private var pipes = [String: MTLComputePipelineState]()                   // keyed by kernel name only: names must be unique across libraries
    private var pipeLibrary = [String: String]()                               // kernel name -> library it was loaded from
    var kernelTime = [String: Double]()                                       // GPU kernel time (s), for measurements

    private init() {
        guard let d = MTLCreateSystemDefaultDevice(), let q = d.makeCommandQueue() else { fatalError("no Metal") }
        dev = d; self.q = q
    }

    /// Kernels from source code (function name -> pipeline). `library` names the Kernels file: reloading it (or a variant of it,
    /// e.g. with other defines) replaces its kernels, while a name already loaded from another library is an error, not a silent override.
    func load(_ src: String, library: String) throws {
        let lib = try compile(src)
        for name in lib.functionNames {
            if let other = pipeLibrary[name], other != library { throw Fail("kernel \(name) is defined in both \(other) and \(library)") }
        }
        for name in lib.functionNames {
            pipes[name] = try dev.makeComputePipelineState(function: lib.makeFunction(name: name)!); pipeLibrary[name] = library
        }
    }

    /// Kernel library from source code (the options of every kernel the program uses).
    func compile(_ src: String) throws -> MTLLibrary {
        let options = MTLCompileOptions(); options.mathMode = .fast; options.mathFloatingPointFunctions = .fast   // performance over bit-exactness
        return try dev.makeLibrary(source: src, options: options)
    }

    /// Kernel pipeline (custom encoding, e.g. with a texture).
    func pipeline(_ name: String) -> MTLComputePipelineState {
        guard let p = pipes[name] else { fatalError("missing kernel \(name) (not loaded)") }
        return p
    }

    func buf<T>(_ a: [T]) -> MTLBuffer { a.withUnsafeBytes { dev.makeBuffer(bytes: $0.baseAddress!, length: max($0.count, 4), options: .storageModeShared)! } }
    func zeros(_ bytes: Int) -> MTLBuffer { let b = dev.makeBuffer(length: max(bytes, 4), options: .storageModeShared)!; memset(b.contents(), 0, max(bytes, 4)); return b }

    /// One kernel dispatch over n threads; arguments: buffers or values (Int32, Float, UInt32) as setBytes.
    func run(_ name: String, _ n: Int, _ args: [Any], cmd: MTLCommandBuffer? = nil) {
        let c = cmd ?? q.makeCommandBuffer()!; let e = c.makeComputeCommandEncoder()!
        guard let p = pipes[name] else { fatalError("missing kernel \(name) (not loaded)") }
        e.setComputePipelineState(p); bind(e, args, name)
        let threadsPerGroup = min(p.maxTotalThreadsPerThreadgroup, 256)
        e.dispatchThreads(MTLSize(width: n, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: threadsPerGroup, height: 1, depth: 1))
        e.endEncoding()
        if cmd == nil { c.commit(); c.waitUntilCompleted(); kernelTime[name, default: 0] += c.gpuEndTime - c.gpuStartTime }
    }

    /// A single group of 1024 threads (scan).
    func run1(_ name: String, _ args: [Any], cmd: MTLCommandBuffer? = nil) { runGroups(name, 1, 1024, args, cmd: cmd) }

    /// `groups` threadgroups of `tg` threads each.
    func runGroups(_ name: String, _ groups: Int, _ tg: Int, _ args: [Any], cmd: MTLCommandBuffer? = nil) {
        let c = cmd ?? q.makeCommandBuffer()!; let e = c.makeComputeCommandEncoder()!
        guard let p = pipes[name] else { fatalError("missing kernel \(name) (not loaded)") }
        e.setComputePipelineState(p); bind(e, args, name)
        e.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
        e.endEncoding()
        if cmd == nil { c.commit(); c.waitUntilCompleted() }
    }

    /// Binds kernel arguments in order: argument i -> [[buffer(i)]].
    @inline(__always) private func bind(_ e: MTLComputeCommandEncoder, _ args: [Any], _ name: String) {
        for (index, arg) in args.enumerated() {
            switch arg {
            case let b as MTLBuffer: e.setBuffer(b, offset: 0, index: index)
            case var v as Int32: e.setBytes(&v, length: 4, index: index)
            case var v as UInt32: e.setBytes(&v, length: 4, index: index)
            case var v as Float: e.setBytes(&v, length: 4, index: index)
            case let v as [Float]: v.withUnsafeBytes { e.setBytes($0.baseAddress!, length: $0.count, index: index) }   // small constants: no buffer
            case let v as [Int32]: v.withUnsafeBytes { e.setBytes($0.baseAddress!, length: $0.count, index: index) }
            case let v as Data: v.withUnsafeBytes { e.setBytes($0.baseAddress!, length: $0.count, index: index) }
            default: fatalError("kernel argument \(name): \(type(of: arg))")
            }
        }
    }

    func batch(_ f: (MTLCommandBuffer) -> Void) { let c = q.makeCommandBuffer()!; f(c); c.commit(); c.waitUntilCompleted() }
}

extension MTLBuffer {
    func floats(_ n: Int) -> [Float] { Array(UnsafeBufferPointer(start: contents().assumingMemoryBound(to: Float.self), count: n)) }
    func ptr<T>(_: T.Type) -> UnsafeMutablePointer<T> { contents().assumingMemoryBound(to: T.self) }
}
