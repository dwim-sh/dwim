import SwiftUI

/// The sample shop's landscape, with the light changing over the lake.
struct Landscape: View {
    enum Time { case morning, evening, night }
    let time: Time

    private var sky: [Color] {
        switch time {
        case .morning: [
            Color(red: 0.27, green: 0.62, blue: 0.79), Color(red: 0.68, green: 0.86, blue: 0.87),
            Color(red: 1, green: 0.85, blue: 0.61),
        ]
        case .evening: [
            Color(red: 0.45, green: 0.34, blue: 0.7), Color(red: 0.98, green: 0.52, blue: 0.52),
            Color(red: 1, green: 0.72, blue: 0.36),
        ]
        case .night: [Color(red: 0.04, green: 0.08, blue: 0.25), .indigo, .cyan]
        }
    }

    var body: some View {
        Canvas { context, size in
            let w = size.width, h = size.height
            let ink = time == .evening ? Color(red: 0.15, green: 0.09, blue: 0.24)
                : Color(red: 0.03, green: 0.13, blue: 0.2)
            func point(_ x: CGFloat, _ y: CGFloat) -> CGPoint { CGPoint(x: x * w, y: y * h) }
            func ridge(_ points: [(CGFloat, CGFloat)], _ color: Color) {
                var path = Path()
                path.move(to: point(0, 1))
                for (x, y) in points { path.addLine(to: point(x, y)) }
                path.addLine(to: point(1, 1))
                path.closeSubpath()
                context.fill(path, with: .color(color))
            }
            let area = Path(CGRect(origin: .zero, size: size))
            context.fill(area, with: .linearGradient(
                Gradient(colors: sky), startPoint: .zero, endPoint: point(0, 0.65)))
            let sun = point(0.71, time == .evening ? 0.4 : 0.28)
            let light = time == .night ? Color.white : Color(red: 1, green: 0.97, blue: 0.8)
            context.fill(area, with: .radialGradient(
                Gradient(colors: [light.opacity(0.7), .clear]), center: sun, startRadius: 0, endRadius: 126))
            for i in 0..<(time == .night ? 63 : 0) {
                let p = point(CGFloat(i * 47 % 101) / 101, CGFloat(i * i * 7 % 47) / 100)
                let r = CGFloat(i % 3 + 1) * 0.6
                context.fill(Path(ellipseIn: CGRect(origin: p, size: CGSize(width: r, height: r))),
                             with: .color(.white.opacity(0.8)))
            }
            let r = h * (time == .night ? 0.08 : 0.13)
            context.fill(Path(ellipseIn: CGRect(x: sun.x - r, y: sun.y - r, width: 2 * r, height: 2 * r)),
                         with: .color(light))
            if time != .night && w > 180 {
                for (x, y, span) in [(0.49, 0.19, 6.0), (0.53, 0.14, 8.0), (0.56, 0.22, 4.0)] {
                    let p = point(x, y)
                    var bird = Path()
                    bird.move(to: CGPoint(x: p.x - span, y: p.y - 3))
                    bird.addQuadCurve(to: p, control: CGPoint(x: p.x - 2, y: p.y - 3))
                    bird.addQuadCurve(to: CGPoint(x: p.x + span, y: p.y - 3),
                                      control: CGPoint(x: p.x + 2, y: p.y - 3))
                    context.stroke(bird, with: .color(ink.opacity(0.6)), lineWidth: 1.2)
                }
            }
            ridge([(0,0.36),(0.09,0.27),(0.16,0.39),(0.29,0.17),(0.37,0.34),
                   (0.43,0.28),(0.57,0.47),(0.64,0.38),(0.73,0.49),(0.91,0.23),(1,0.38)],
                  ink.opacity(0.3))
            ridge([(0,0.26),(0.14,0.49),(0.23,0.4),(0.35,0.54),(0.46,0.44),
                   (0.58,0.58),(0.67,0.51),(0.73,0.56),(0.86,0.39),(1,0.32)], ink.opacity(0.5))
            let lake = Path(CGRect(x: 0, y: h * 0.6, width: w, height: h * 0.4))
            context.fill(lake, with: .linearGradient(
                Gradient(colors: [sky[2].opacity(0.82), ink]), startPoint: point(0, 0.6), endPoint: point(0, 1)))
            for i in 0..<37 {
                let width = CGFloat(3 + i * 17 % 39)
                let x = sun.x + CGFloat(i * 31 % 61) - 30
                let y = h * (0.61 + CGFloat(i) * 0.008)
                context.fill(Path(CGRect(x: x - width / 2, y: y, width: width, height: 1)),
                             with: .color(light.opacity(0.55)))
            }
            ridge([(0,0.35),(0.18,0.54),(0.31,0.59),(0.45,0.7),(0.63,0.79),
                   (0.82,0.88),(0.87,0.78),(1,0.65)], ink.opacity(0.9))
            for i in 0..<120 {
                let x = CGFloat(i) / 119
                guard x < 0.46 || x > 0.81 else { continue }
                let base = x < 0.46 ? 0.45 + x * 0.75 : 0.99 - (x - 0.81) * 1.8
                let height = h / 206 * CGFloat(12 + (i * 73 % 53)) * (x < 0.46 ? 1 - x * 1.9 : (x - 0.8) * 8)
                let p = point(x, base)
                for j in 0..<3 {
                    let y = p.y - height + CGFloat(j) * height * 0.23
                    let half = height * (0.1 + CGFloat(j) * 0.03)
                    var tree = Path()
                    tree.move(to: CGPoint(x: p.x, y: y))
                    tree.addLine(to: CGPoint(x: p.x - half, y: y + height * 0.56))
                    tree.addLine(to: CGPoint(x: p.x + half, y: y + height * 0.56))
                    context.fill(tree, with: .color(ink))
                }
            }
            context.fill(area, with: .linearGradient(Gradient(colors: [.clear, ink.opacity(0.88)]),
                                                       startPoint: point(0, 0.42), endPoint: point(0, 1)))
        }
        .accessibilityHidden(true)
    }
}
