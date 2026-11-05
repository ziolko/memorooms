// Generator losowy wspólny ze stage3 (stage3/lib/rng.py): SplitMix64, te same ciągi prób w Pythonie i w Swifcie.
import Foundation

struct SplitMix {
    var s: UInt64
    init(_ seed: UInt64) { s = seed }

    mutating func next() -> UInt64 {
        s &+= 0x9E3779B97F4A7C15; var z = s
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9; z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }

    /// k różnych indeksów < n w kolejności losowania.
    mutating func distinct(_ n: Int, _ k: Int) -> [Int] {
        var out = [Int]()
        while out.count < k { let i = Int(next() % UInt64(n)); if !out.contains(i) { out.append(i) } }
        return out
    }

    /// n liczb z rozkładu normalnego (Box-Muller z par, tylko cos) jak stage3/lib/rng.py normals.
    mutating func normals(_ n: Int) -> [Float] {
        (0..<n).map { _ in
            let u1 = (Double(next() >> 11) + 1) / 9007199254740992.0, u2 = Double(next() >> 11) / 9007199254740992.0
            return Float((-2 * log(u1)).squareRoot() * cos(2 * Double.pi * u2))
        }
    }

    /// Fisher-Yates od końca: j = next() % (i + 1) (jak rng.py permutation).
    mutating func permutation<T>(_ a0: [T]) -> [T] {
        var a = a0
        if a.count < 2 { return a }
        for i in stride(from: a.count - 1, through: 1, by: -1) { let j = Int(next() % UInt64(i + 1)); a.swapAt(i, j) }
        return a
    }
}
