// Metal: device, queue, kernel libraries compiled from source at runtime (without the `metal` tool from Xcode),
// buffers shared with the CPU (unified memory) and dispatching one-dimensional kernels.
import Foundation
import Metal

final class GPU {
    static let shared = GPU()
    let dev: MTLDevice, q: MTLCommandQueue
    private var pipes = [String: MTLComputePipelineState]()
    var kernelTime = [String: Double]()                                       // GPU kernel time (s), for measurements

    private init() {
        guard let d = MTLCreateSystemDefaultDevice(), let q = d.makeCommandQueue() else { fatalError("no Metal") }
        dev = d; self.q = q
    }

    /// Kernels from source code (function name -> pipeline).
    func load(_ src: String) throws {
        let o = MTLCompileOptions(); o.mathMode = .fast; o.mathFloatingPointFunctions = .fast   // performance over bit-exactness (decision of 2026-11-05)
        let lib = try dev.makeLibrary(source: src, options: o)
        for n in lib.functionNames { pipes[n] = try dev.makeComputePipelineState(function: lib.makeFunction(name: n)!) }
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
        e.setComputePipelineState(p)
        for (i, a) in args.enumerated() {
            switch a {
            case let b as MTLBuffer: e.setBuffer(b, offset: 0, index: i)
            case var v as Int32: e.setBytes(&v, length: 4, index: i)
            case var v as UInt32: e.setBytes(&v, length: 4, index: i)
            case var v as Float: e.setBytes(&v, length: 4, index: i)
            case let v as [Float]: v.withUnsafeBytes { e.setBytes($0.baseAddress!, length: $0.count, index: i) }   // small constants: no buffer
            case let v as [Int32]: v.withUnsafeBytes { e.setBytes($0.baseAddress!, length: $0.count, index: i) }
            case let v as Data: v.withUnsafeBytes { e.setBytes($0.baseAddress!, length: $0.count, index: i) }
            default: fatalError("kernel argument \(name): \(type(of: a))")
            }
        }
        let tg = min(p.maxTotalThreadsPerThreadgroup, 256)
        e.dispatchThreads(MTLSize(width: n, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
        e.endEncoding()
        if cmd == nil { c.commit(); c.waitUntilCompleted(); kernelTime[name, default: 0] += c.gpuEndTime - c.gpuStartTime }
    }

    /// A single group of 1024 threads (scan).
    func run1(_ name: String, _ args: [Any], cmd: MTLCommandBuffer? = nil) { runGroups(name, 1, 1024, args, cmd: cmd) }

    /// groups groups of tg threads each.
    func runGroups(_ name: String, _ groups: Int, _ tg: Int, _ args: [Any], cmd: MTLCommandBuffer? = nil) {
        let c = cmd ?? q.makeCommandBuffer()!; let e = c.makeComputeCommandEncoder()!
        guard let p = pipes[name] else { fatalError("missing kernel \(name) (not loaded)") }
        e.setComputePipelineState(p); bind(e, args, name)
        e.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
        e.endEncoding()
        if cmd == nil { c.commit(); c.waitUntilCompleted() }
    }

    private func bind(_ e: MTLComputeCommandEncoder, _ args: [Any], _ name: String) {
        for (i, a) in args.enumerated() {
            switch a {
            case let b as MTLBuffer: e.setBuffer(b, offset: 0, index: i)
            case var v as Int32: e.setBytes(&v, length: 4, index: i)
            case var v as UInt32: e.setBytes(&v, length: 4, index: i)
            case var v as Float: e.setBytes(&v, length: 4, index: i)
            case let v as [Float]: v.withUnsafeBytes { e.setBytes($0.baseAddress!, length: $0.count, index: i) }
            case let v as [Int32]: v.withUnsafeBytes { e.setBytes($0.baseAddress!, length: $0.count, index: i) }
            case let v as Data: v.withUnsafeBytes { e.setBytes($0.baseAddress!, length: $0.count, index: i) }
            default: fatalError("kernel argument \(name): \(type(of: a))")
            }
        }
    }

    func batch(_ f: (MTLCommandBuffer) -> Void) { let c = q.makeCommandBuffer()!; f(c); c.commit(); c.waitUntilCompleted() }
}

extension MTLBuffer {
    func floats(_ n: Int) -> [Float] { Array(UnsafeBufferPointer(start: contents().assumingMemoryBound(to: Float.self), count: n)) }
    func ptr<T>(_: T.Type) -> UnsafeMutablePointer<T> { contents().assumingMemoryBound(to: T.self) }
}
