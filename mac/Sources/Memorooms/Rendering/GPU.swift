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
        if ProcessInfo.processInfo.environment["MEMOROOMS_KTIME"] != nil, d.supportsCounterSampling(.atStageBoundary),
           let set = d.counterSets?.first(where: { $0.name == MTLCommonCounterSet.timestamp.rawValue }) {
            let desc = MTLCounterSampleBufferDescriptor(); desc.counterSet = set; desc.storageMode = .shared; desc.sampleCount = 2 * Self.KT_MAX
            do { kt = try d.makeCounterSampleBuffer(descriptor: desc) } catch { print("KTIME unavailable: \(error)") }; (ktCpu0, ktGpu0) = d.sampleTimestamps()
        }
    }

    // per-kernel GPU time (MEMOROOMS_KTIME): timestamps at the start and end of every compute encoder, resolved after each wait
    static let KT_MAX = 2048                                       // sample buffer limit: 32 KB = 4096 timestamps
    private var kt: MTLCounterSampleBuffer?, ktNames = [String](), ktCpu0: MTLTimestamp = 0, ktGpu0: MTLTimestamp = 0
    private(set) var ktSum = [String: Double](), ktCount = [String: Int](), ktOverlap = 0.0
    private func encoder(_ c: MTLCommandBuffer, _ name: String) -> MTLComputeCommandEncoder {
        guard let kt, ktNames.count < Self.KT_MAX else { return c.makeComputeCommandEncoder()! }
        let pd = MTLComputePassDescriptor(), a = pd.sampleBufferAttachments[0]!
        a.sampleBuffer = kt; a.startOfEncoderSampleIndex = 2 * ktNames.count; a.endOfEncoderSampleIndex = 2 * ktNames.count + 1
        ktNames.append(name); return c.makeComputeCommandEncoder(descriptor: pd)!
    }
    private func ktCollect() {
        guard let kt, !ktNames.isEmpty, let data = try? kt.resolveCounterRange(0..<(2 * ktNames.count)) else { ktNames = []; return }
        let (cpu1, gpu1) = dev.sampleTimestamps()
        let nsPerTick = Double(cpu1 - ktCpu0) / Double(max(gpu1 - ktGpu0, 1))
        // encoders without dependencies run concurrently: every instant is split equally among the encoders active then
        var iv = [(Double, Double, String)]()
        data.withUnsafeBytes { raw in
            let ts = raw.bindMemory(to: MTLCounterResultTimestamp.self)
            for (i, name) in ktNames.enumerated() where ts[2 * i + 1].timestamp > ts[2 * i].timestamp && ts[2 * i].timestamp != MTLCounterErrorValue {
                iv.append((Double(ts[2 * i].timestamp) * nsPerTick * 1e-9, Double(ts[2 * i + 1].timestamp) * nsPerTick * 1e-9, name)); ktCount[name, default: 0] += 1
            }
        }
        let edges = Array(Set(iv.flatMap { [$0.0, $0.1] })).sorted()
        for k in 0..<max(edges.count - 1, 0) {
            let a = edges[k], b = edges[k + 1], active = iv.filter { $0.0 <= a && $0.1 >= b }
            for x in active { ktSum[x.2, default: 0] += (b - a) / Double(active.count) }
            if active.count > 1 { ktOverlap += b - a }
        }
        ktNames = []
    }
    func ktReport(steps: Int) {
        guard kt != nil else { return }
        let total = ktSum.values.reduce(0, +)
        print(String(format: "KTIME total %.2f s (%.2f ms/step), concurrent %.2f ms/step", total, total / Double(steps) * 1000, ktOverlap / Double(steps) * 1000))
        for (name, t) in ktSum.sorted(by: { $0.value > $1.value }) {
            print(String(format: "KTIME %-14@ %8.2f ms/step %5.1f %%  (%d calls)", name as NSString, t / Double(steps) * 1000, t / total * 100, ktCount[name] ?? 0))
        }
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
        let c = cmd ?? q.makeCommandBuffer()!; let e = encoder(c, name)
        guard let p = pipes[name] else { fatalError("missing kernel \(name) (not loaded)") }
        e.setComputePipelineState(p); bind(e, args, name)
        let threadsPerGroup = min(p.maxTotalThreadsPerThreadgroup, 256)
        e.dispatchThreads(MTLSize(width: n, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: threadsPerGroup, height: 1, depth: 1))
        e.endEncoding()
        if cmd == nil { c.commit(); c.waitUntilCompleted(); kernelTime[name, default: 0] += c.gpuEndTime - c.gpuStartTime; ktCollect() }
    }

    /// Exclusive scan of n UInt32 (sort library): one group for small n, otherwise block sums -> their scan -> per-block scans; total -> total[0].
    static let SCAN_BLOCK = 8192                                                // = SCAN_BLOCK in sort.metal
    private var scanBufs = [MTLBuffer]()
    func scan(_ a: MTLBuffer, _ o: MTLBuffer, _ n: Int, _ total: MTLBuffer, cmd: MTLCommandBuffer) {
        let nb = (n + Self.SCAN_BLOCK - 1) / Self.SCAN_BLOCK
        if nb <= 4 { run1("scan_excl", [a, o, Int32(n), total], cmd: cmd); return }
        if scanBufs.isEmpty || scanBufs[0].length < 4 * nb { scanBufs = [zeros(4 * nb), zeros(4 * nb)] }
        let sums = scanBufs[0], offs = scanBufs[1]
        runGroups("scan_sums", nb, 1024, [a, sums, Int32(n)], cmd: cmd)
        run1("scan_excl", [sums, offs, Int32(nb), total], cmd: cmd)
        runGroups("scan_blocks", nb, 1024, [a, o, Int32(n), offs], cmd: cmd)
    }

    /// A single group of 1024 threads (scan).
    func run1(_ name: String, _ args: [Any], cmd: MTLCommandBuffer? = nil) { runGroups(name, 1, 1024, args, cmd: cmd) }

    /// `groups` threadgroups of `tg` threads each.
    func runGroups(_ name: String, _ groups: Int, _ tg: Int, _ args: [Any], cmd: MTLCommandBuffer? = nil) {
        let c = cmd ?? q.makeCommandBuffer()!; let e = encoder(c, name)
        guard let p = pipes[name] else { fatalError("missing kernel \(name) (not loaded)") }
        e.setComputePipelineState(p); bind(e, args, name)
        e.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
        e.endEncoding()
        if cmd == nil { c.commit(); c.waitUntilCompleted(); ktCollect() }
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

    func batch(_ f: (MTLCommandBuffer) -> Void) { let c = q.makeCommandBuffer()!; f(c); c.commit(); c.waitUntilCompleted(); ktCollect() }
}

extension MTLBuffer {
    func floats(_ n: Int) -> [Float] { Array(UnsafeBufferPointer(start: contents().assumingMemoryBound(to: Float.self), count: n)) }
    func ptr<T>(_: T.Type) -> UnsafeMutablePointer<T> { contents().assumingMemoryBound(to: T.self) }
}
