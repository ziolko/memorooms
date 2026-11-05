// Metal: urządzenie, kolejka, biblioteki kerneli kompilowane ze źródła w trakcie działania (bez narzędzia `metal` z Xcode),
// bufory współdzielone z CPU (pamięć zunifikowana) i uruchamianie kerneli jednowymiarowych.
import Foundation
import Metal

final class GPU {
    static let shared = GPU()
    let dev: MTLDevice, q: MTLCommandQueue
    private var pipes = [String: MTLComputePipelineState]()
    var kernelTime = [String: Double]()                                       // czas GPU kerneli (s), do pomiarów

    private init() {
        guard let d = MTLCreateSystemDefaultDevice(), let q = d.makeCommandQueue() else { fatalError("brak Metal") }
        dev = d; self.q = q
    }

    /// Kernele z kodu źródłowego (nazwa funkcji -> potok).
    func load(_ src: String) throws {
        let o = MTLCompileOptions(); o.mathMode = .fast; o.mathFloatingPointFunctions = .fast   // wydajność ponad zgodność bitową (decyzja 5.11)
        let lib = try dev.makeLibrary(source: src, options: o)
        for n in lib.functionNames { pipes[n] = try dev.makeComputePipelineState(function: lib.makeFunction(name: n)!) }
    }

    /// Potok kernela (własne kodowanie, np. z teksturą).
    func pipeline(_ name: String) -> MTLComputePipelineState {
        guard let p = pipes[name] else { fatalError("brak kernela \(name) (nie wczytany)") }
        return p
    }

    func buf<T>(_ a: [T]) -> MTLBuffer { a.withUnsafeBytes { dev.makeBuffer(bytes: $0.baseAddress!, length: max($0.count, 4), options: .storageModeShared)! } }
    func zeros(_ bytes: Int) -> MTLBuffer { let b = dev.makeBuffer(length: max(bytes, 4), options: .storageModeShared)!; memset(b.contents(), 0, max(bytes, 4)); return b }

    /// Jedno wywołanie kernela na n wątkach; argumenty: bufory albo wartości (Int32, Float, UInt32) jako setBytes.
    func run(_ name: String, _ n: Int, _ args: [Any], cmd: MTLCommandBuffer? = nil) {
        let c = cmd ?? q.makeCommandBuffer()!; let e = c.makeComputeCommandEncoder()!
        guard let p = pipes[name] else { fatalError("brak kernela \(name) (nie wczytany)") }
        e.setComputePipelineState(p)
        for (i, a) in args.enumerated() {
            switch a {
            case let b as MTLBuffer: e.setBuffer(b, offset: 0, index: i)
            case var v as Int32: e.setBytes(&v, length: 4, index: i)
            case var v as UInt32: e.setBytes(&v, length: 4, index: i)
            case var v as Float: e.setBytes(&v, length: 4, index: i)
            case let v as [Float]: v.withUnsafeBytes { e.setBytes($0.baseAddress!, length: $0.count, index: i) }   // małe stałe: bez bufora
            case let v as [Int32]: v.withUnsafeBytes { e.setBytes($0.baseAddress!, length: $0.count, index: i) }
            case let v as Data: v.withUnsafeBytes { e.setBytes($0.baseAddress!, length: $0.count, index: i) }
            default: fatalError("argument kernela \(name): \(type(of: a))")
            }
        }
        let tg = min(p.maxTotalThreadsPerThreadgroup, 256)
        e.dispatchThreads(MTLSize(width: n, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
        e.endEncoding()
        if cmd == nil { c.commit(); c.waitUntilCompleted(); kernelTime[name, default: 0] += c.gpuEndTime - c.gpuStartTime }
    }

    /// Jedna grupa 1024 wątków (skan).
    func run1(_ name: String, _ args: [Any], cmd: MTLCommandBuffer? = nil) { runGroups(name, 1, 1024, args, cmd: cmd) }

    /// groups grup po tg wątków.
    func runGroups(_ name: String, _ groups: Int, _ tg: Int, _ args: [Any], cmd: MTLCommandBuffer? = nil) {
        let c = cmd ?? q.makeCommandBuffer()!; let e = c.makeComputeCommandEncoder()!
        guard let p = pipes[name] else { fatalError("brak kernela \(name) (nie wczytany)") }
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
            default: fatalError("argument kernela \(name): \(type(of: a))")
            }
        }
    }

    func batch(_ f: (MTLCommandBuffer) -> Void) { let c = q.makeCommandBuffer()!; f(c); c.commit(); c.waitUntilCompleted() }
}

extension MTLBuffer {
    func floats(_ n: Int) -> [Float] { Array(UnsafeBufferPointer(start: contents().assumingMemoryBound(to: Float.self), count: n)) }
    func ptr<T>(_: T.Type) -> UnsafeMutablePointer<T> { contents().assumingMemoryBound(to: T.self) }
}
