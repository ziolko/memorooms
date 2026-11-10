// Order statistics.
import Foundation

/// Median (mean of the two middle values for an even count).
func median(_ a: [Double]) -> Double {
    let s = a.sorted(), n = s.count
    return n % 2 == 1 ? s[n / 2] : (s[n / 2 - 1] + s[n / 2]) / 2
}
