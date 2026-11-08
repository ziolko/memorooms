// Zmiana rozmiaru jak Pillow (Image.resize): filtr splotowy rozdzielny, nośnik filtra × skala przy zmniejszaniu, wagi znormalizowane
// i zaokrąglone do stałego przecinka (22 bity), najpierw w poziomie, potem w pionie, wynik 8-bitowy po każdym przejściu.
// Potrzebne, żeby wejście sieci (krok 2) było takie jak w Pythonie (PIL: resize 640×480 dwusześciennie, procesor HF: 384×384 dwuliniowo).
import Foundation

enum Resample {
    enum Filter { case bilinear, bicubic }
    static let PREC = 22

    static func weights(_ inSize: Int, _ outSize: Int, _ f: Filter) -> (starts: [Int], ks: [[Int32]]) {
        let scale = Double(inSize) / Double(outSize), fs = max(scale, 1.0)
        let support = (f == .bilinear ? 1.0 : 2.0) * fs
        func flt(_ x0: Double) -> Double {
            let x = abs(x0)
            switch f {
            case .bilinear: return x < 1 ? 1 - x : 0
            case .bicubic:                                                      // a = -0.5
                let a = -0.5
                if x < 1 { return ((a + 2) * x - (a + 3)) * x * x + 1 }
                if x < 2 { return (((x - 5) * x + 8) * x - 4) * a }
                return 0
            }
        }
        var starts = [Int](), ks = [[Int32]]()
        for xx in 0..<outSize {
            let center = (Double(xx) + 0.5) * scale
            let xmin = max(Int(center - support + 0.5), 0), xmax = min(Int(center + support + 0.5), inSize) - xmin
            var k = [Double](repeating: 0, count: xmax); var ww = 0.0
            for j in 0..<xmax { let w = flt((Double(j + xmin) - center + 0.5) / fs); k[j] = w; ww += w }
            let kk = k.map { v -> Int32 in let t = (ww != 0 ? v / ww : 0) * Double(1 << PREC); return Int32(t < 0 ? (t - 0.5).rounded(.towardZero) : (t + 0.5).rounded(.towardZero)) }
            starts.append(xmin); ks.append(kk)
        }
        return (starts, ks)
    }

    @inline(__always) static func clip8(_ s: Int64) -> UInt8 { let v = s >> Int64(PREC); return v < 0 ? 0 : (v > 255 ? 255 : UInt8(v)) }

    static func resize(_ im: Image8, _ ow: Int, _ oh: Int, _ f: Filter) -> Image8 {
        var cur = im
        if ow != im.w {
            let (st, ks) = weights(im.w, ow, f); var o = Image8(w: ow, h: im.h, c: im.c)
            for y in 0..<im.h {
                for x in 0..<ow {
                    for ch in 0..<im.c {
                        var s = Int64(1 << (PREC - 1))
                        for (j, k) in ks[x].enumerated() { s += Int64(cur.px[(y * im.w + st[x] + j) * im.c + ch]) * Int64(k) }
                        o.px[(y * ow + x) * im.c + ch] = clip8(s)
                    }
                }
            }
            cur = o
        }
        if oh != im.h {
            let (st, ks) = weights(im.h, oh, f); var o = Image8(w: cur.w, h: oh, c: cur.c)
            for y in 0..<oh {
                for x in 0..<cur.w {
                    for ch in 0..<cur.c {
                        var s = Int64(1 << (PREC - 1))
                        for (j, k) in ks[y].enumerated() { s += Int64(cur.px[((st[y] + j) * cur.w + x) * cur.c + ch]) * Int64(k) }
                        o.px[(y * cur.w + x) * cur.c + ch] = clip8(s)
                    }
                }
            }
            cur = o
        }
        return cur
    }
}
