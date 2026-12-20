import WidgetKit
import SwiftUI
import CoreML
import VideoToolbox
import UIKit

struct ArtEntry: TimelineEntry {
    let date: Date
    let image: UIImage?
}

struct ArtProvider: TimelineProvider {
    func placeholder(in context: Context) -> ArtEntry {
        ArtEntry(date: Date(), image: nil)
    }

    func getSnapshot(in context: Context, completion: @escaping (ArtEntry) -> Void) {
        print("[VisualWorksWidget] getSnapshot called (family: \(context.family))")
        DispatchQueue.global(qos: .userInitiated).async {
            let image = WidgetArtGenerator.generate()
            completion(ArtEntry(date: Date(), image: image))
        }
    }

    func getTimeline(in context: Context, completion: @escaping (Timeline<ArtEntry>) -> Void) {
        print("[VisualWorksWidget] getTimeline called (family: \(context.family))")
        DispatchQueue.global(qos: .userInitiated).async {
            let now = Date()
            let image = WidgetArtGenerator.generate()
            let entry = ArtEntry(date: now, image: image)
            let nextRefresh = Calendar.current.date(byAdding: .minute, value: 2, to: now) ?? now.addingTimeInterval(120)
            print("[VisualWorksWidget] Next refresh requested for \(nextRefresh)")
            let timeline = Timeline(entries: [entry], policy: .after(nextRefresh))
            completion(timeline)
        }
    }
}

struct VisualWorksWidget: Widget {
    let kind: String = "VisualWorksWidget"

    var body: some WidgetConfiguration {
        StaticConfiguration(kind: kind, provider: ArtProvider()) { entry in
            VisualWorksWidgetEntryView(entry: entry)
        }
        .configurationDisplayName("Dream Art")
        .description("Fresh AI-generated art, refreshed every couple of minutes.")
        .supportedFamilies([.systemSmall, .systemMedium, .systemLarge, .systemExtraLarge])
    }
}

struct VisualWorksWidgetEntryView: View {
    let entry: ArtEntry

    var body: some View {
        Group {
            if entry.image == nil {
                Image(systemName: "sparkles")
                    .font(.system(size: 32, weight: .light))
                    .foregroundStyle(.tertiary)
            } else {
                Color.clear
            }
        }
        .containerBackground(for: .widget) {
            if let image = entry.image {
                Image(uiImage: image)
                    .resizable()
                    .interpolation(.high)
                    .aspectRatio(contentMode: .fill)
            } else {
                Color(uiColor: .systemGroupedBackground)
            }
        }
    }
}

enum WidgetArtGenerator {
    static func generate() -> UIImage? {
        let startedAt = Date()
        print("[VisualWorksWidget] Generation starting at \(startedAt)")

        let config = MLModelConfiguration()
        config.computeUnits = .cpuAndNeuralEngine

        do {
            let dcgan = try DCGAN(configuration: config)
            let esrgan = try RealESRGAN(configuration: config)

            let multiArray = try MLMultiArray(shape: [1, 100, 1, 1], dataType: .float32)
            for i in 0..<100 {
                multiArray[i] = NSNumber(value: randn())
            }

            print("[VisualWorksWidget] Running DCGAN")
            let dcganOut = try dcgan.prediction(input: DCGANInput(input: multiArray))

            print("[VisualWorksWidget] Running Real-ESRGAN upscale")
            let esrganOut = try esrgan.prediction(input: RealESRGANInput(inputImage: dcganOut.outputImage))

            var cgImage: CGImage?
            VTCreateCGImageFromCVPixelBuffer(esrganOut.outputImage, options: nil, imageOut: &cgImage)
            if let cgImage {
                let elapsed = Date().timeIntervalSince(startedAt)
                print("[VisualWorksWidget] Generated \(cgImage.width)x\(cgImage.height) image in \(String(format: "%.2f", elapsed))s")
                return UIImage(cgImage: cgImage)
            } else {
                print("[VisualWorksWidget] Failed to convert pixel buffer to CGImage")
            }
        } catch {
            print("[VisualWorksWidget] Generation error: \(error)")
        }
        return nil
    }

    private static func randn() -> Float {
        let u1 = Float.random(in: .leastNonzeroMagnitude...1)
        let u2 = Float.random(in: .leastNonzeroMagnitude...1)
        return sqrt(-2 * log(u1)) * cos(2 * .pi * u2)
    }
}

#Preview(as: .systemSmall) {
    VisualWorksWidget()
} timeline: {
    ArtEntry(date: .now, image: nil)
}
