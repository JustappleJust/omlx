// SPDX-License-Identifier: Apache-2.0

import CoreImage
import Foundation
import ImageIO
import UniformTypeIdentifiers
import Vision

enum ForegroundError: Error {
    case invalidArguments
    case invalidImage
    case pngEncodingFailed
    case outputTooLarge
}

private func alphaBounds(of image: CGImage) throws -> CGRect? {
    guard let storage = image.dataProvider?.data, let bytes = CFDataGetBytePtr(storage) else {
        throw ForegroundError.pngEncodingFailed
    }
    return withExtendedLifetime(storage) {
        var left = image.width, right = -1, top = image.height, bottom = -1
        for y in 0..<image.height {
            let row = bytes.advanced(by: y * image.bytesPerRow)
            for x in 0..<image.width where row[4 * x + 3] != 0 {
                left = min(left, x)
                right = max(right, x)
                top = min(top, y)
                bottom = y
            }
        }
        guard right >= left else { return nil }
        return CGRect(x: left, y: top, width: right - left + 1, height: bottom - top + 1)
    }
}

private func extractForegrounds(
    input: URL, outputDirectory: URL, limit: Int, byteLimit: Int
) throws -> Int {
    guard let image = CIImage(contentsOf: input) else {
        throw ForegroundError.invalidImage
    }

    let handler = VNImageRequestHandler(ciImage: image)
    let request = VNGenerateForegroundInstanceMaskRequest()
    try handler.perform([request])
    guard let observation = request.results?.first, !observation.allInstances.isEmpty else {
        return 0
    }

    let context = CIContext()
    let sRGB = CGColorSpace(name: CGColorSpace.sRGB)!
    var remainingBytes = byteLimit
    var count = 0
    for instance in observation.allInstances {
        if count == limit { break }
        try autoreleasepool {
            let buffer = try observation.generateMaskedImage(
                ofInstances: IndexSet(integer: instance),
                from: handler,
                croppedToInstancesExtent: true
            )
            let foreground = CIImage(cvPixelBuffer: buffer)
            guard let rgba = context.createCGImage(
                foreground, from: foreground.extent, format: .RGBA8, colorSpace: sRGB
            ) else {
                throw ForegroundError.pngEncodingFailed
            }
            // Alpha at a Vision crop edge can round down to zero in RGBA8.
            guard let bounds = try alphaBounds(of: rgba) else { return }
            let png = NSMutableData()
            guard let cropped = rgba.cropping(to: bounds),
                  let destination = CGImageDestinationCreateWithData(
                    png, UTType.png.identifier as CFString, 1, nil
                  ) else {
                throw ForegroundError.pngEncodingFailed
            }
            CGImageDestinationAddImage(destination, cropped, nil)
            guard CGImageDestinationFinalize(destination) else {
                throw ForegroundError.pngEncodingFailed
            }
            guard png.length <= remainingBytes else {
                throw ForegroundError.outputTooLarge
            }
            try png.write(to: outputDirectory.appendingPathComponent("\(count).png"))
            remainingBytes -= png.length
            count += 1
        }
    }
    return count
}

let arguments = Array(CommandLine.arguments.dropFirst())
if arguments == ["--version"] {
    print("macos-vision 1")
    exit(EXIT_SUCCESS)
}

do {
    guard arguments.count == 4,
          let limit = Int(arguments[2]), limit > 0,
          let byteLimit = Int(arguments[3]), byteLimit > 0 else {
        throw ForegroundError.invalidArguments
    }
    let count = try extractForegrounds(
        input: URL(fileURLWithPath: arguments[0]),
        outputDirectory: URL(fileURLWithPath: arguments[1], isDirectory: true),
        limit: limit,
        byteLimit: byteLimit
    )
    print(count)
} catch ForegroundError.outputTooLarge {
    exit(2)
} catch {
    FileHandle.standardError.write(Data("macos-vision: \(error)\n".utf8))
    exit(EXIT_FAILURE)
}
