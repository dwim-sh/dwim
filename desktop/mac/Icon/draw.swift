// `swift draw.swift OUT.icns` draws the app's icon from the layers beside
// this file, in the sizes macOS asks for.
//
// The layers are what Apple's Icon Composer takes: 1024 points, to the
// edges, without the shape. An `.icns` is shown as it is, so the shape and
// the shadow of a Mac icon are added here.

import AppKit
import SwiftUI

let here = URL(filePath: #filePath).deletingLastPathComponent()
let layers = ["background", "robot"].map { name in
    guard let image = NSImage(contentsOf: here.appending(path: "\(name).svg")) else {
        fatalError("\(name).svg cannot be read")
    }
    return image
}

/// The icon as a picture of `side` pixels.
func picture(_ side: Int) -> Data {
    let bitmap = NSBitmapImageRep(
        bitmapDataPlanes: nil, pixelsWide: side, pixelsHigh: side, bitsPerSample: 8,
        samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
        bytesPerRow: 0, bitsPerPixel: 0)!.retagging(with: .sRGB)!
    let drawing = NSGraphicsContext(bitmapImageRep: bitmap)!
    NSGraphicsContext.current = drawing
    let context = drawing.cgContext
    context.interpolationQuality = .high
    let scale = CGFloat(side) / 1024
    context.scaleBy(x: scale, y: scale)

    // Apple's grid: a shape of 824 in the middle of 1024.
    let frame = CGRect(x: 100, y: 100, width: 824, height: 824)
    let shape = RoundedRectangle(cornerRadius: 185.4, style: .continuous).path(in: frame).cgPath
    // A shadow is measured in pixels, whatever the scale.
    context.setShadow(
        offset: CGSize(width: 0, height: -10 * scale), blur: 20 * scale,
        color: CGColor(gray: 0, alpha: 0.3))
    context.beginTransparencyLayer(auxiliaryInfo: nil)
    context.addPath(shape)
    context.clip()
    layers.forEach { $0.draw(in: frame) }
    context.endTransparencyLayer()
    return bitmap.representation(using: .png, properties: [:])!
}

guard CommandLine.arguments.count == 2 else { fatalError("usage: swift draw.swift OUT.icns") }
let files = FileManager.default
let set = files.temporaryDirectory.appending(path: "\(UUID()).iconset")
try files.createDirectory(at: set, withIntermediateDirectories: true)
for points in [16, 32, 128, 256, 512] {
    try picture(points).write(to: set.appending(path: "icon_\(points)x\(points).png"))
    try picture(points * 2).write(to: set.appending(path: "icon_\(points)x\(points)@2x.png"))
}
let pack = try Process.run(
    URL(filePath: "/usr/bin/iconutil"),
    arguments: ["-c", "icns", set.path, "-o", CommandLine.arguments[1]])
pack.waitUntilExit()
try files.removeItem(at: set)
exit(pack.terminationStatus)
