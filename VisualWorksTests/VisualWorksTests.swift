import CoreML
import Testing
@testable import VisualWorks

struct VisualWorksTests {
    @Test @MainActor
    func bundledModelsGeneratePainting() throws {
        let config = MLModelConfiguration()
        config.computeUnits = .cpuOnly
        let generator = try DCGAN(configuration: config)
        let upscaler = try RealESRGAN(configuration: config)
        let noise = try MLMultiArray(shape: [1, 100, 1, 1], dataType: .float32)
        for index in 0..<noise.count {
            noise[index] = NSNumber(value: sin(Double(index)))
        }

        let base = try generator.prediction(input: noise).outputImage
        #expect(CVPixelBufferGetWidth(base) == 64)
        #expect(CVPixelBufferGetHeight(base) == 64)
        let painting = try upscaler.prediction(inputImage: base).outputImage
        #expect(CVPixelBufferGetWidth(painting) == 256)
        #expect(CVPixelBufferGetHeight(painting) == 256)
    }
}
