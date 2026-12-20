import SwiftUI
import CoreML
import VideoToolbox

nonisolated enum AspectRatio: String, CaseIterable, Identifiable {
    case square = "1:1"
    case widescreen = "16:9"
    case vertical = "9:16"
    case standard = "4:3"
    case portrait = "3:4"

    var id: String { self.rawValue }

    var ratio: CGFloat {
        switch self {
        case .square: return 1.0
        case .widescreen: return 16.0 / 9.0
        case .vertical: return 9.0 / 16.0
        case .standard: return 4.0 / 3.0
        case .portrait: return 3.0 / 4.0
        }
    }
}

struct ContentView: View {
    @State private var generatedImage: UIImage?
    @State private var isGenerating = false
    @State private var generationStatus = ""
    @State private var selectedRatio: AspectRatio = .square
    @State private var showSaveSuccess = false
    @State private var errorMessage: String? = nil
    @State private var hapticTrigger = 0

    let dcganModel: DCGAN? = {
        do {
            let config = MLModelConfiguration()
            config.computeUnits = .all
            return try DCGAN(configuration: config)
        } catch {
            print("Error loading DCGAN model: \(error)")
            return nil
        }
    }()

    let esrganModel: RealESRGAN? = {
        do {
            let config = MLModelConfiguration()
            config.computeUnits = .all
            return try RealESRGAN(configuration: config)
        } catch {
            print("Error loading RealESRGAN model: \(error)")
            return nil
        }
    }()

    var body: some View {
        NavigationStack {
            ZStack {
                // Background
                Color(uiColor: .systemGroupedBackground).edgesIgnoringSafeArea(.all)

                // Centered Artwork Area
                Group {
                    if let image = generatedImage {
                        Image(uiImage: image)
                            .resizable()
                            .interpolation(.high)
                            .aspectRatio(selectedRatio.ratio, contentMode: selectedRatio == .vertical ? .fill : .fit)
                            .frame(maxWidth: .infinity, maxHeight: .infinity)
                            .transition(.opacity)
                    } else if isGenerating {
                        VStack(spacing: 20) {
                            ProgressView()
                                .scaleEffect(1.5)
                            Text(generationStatus)
                                .font(.headline)
                                .foregroundStyle(.secondary)
                        }
                    }
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .ignoresSafeArea()
                .animation(.spring(response: 0.5, dampingFraction: 0.8), value: selectedRatio)

                // Error message overlay
                VStack {
                    if let error = errorMessage {
                        Text(error)
                            .font(.footnote)
                            .foregroundColor(.white)
                            .padding(.horizontal, 16)
                            .padding(.vertical, 8)
                            .background(Capsule().fill(Color.red.opacity(0.8)))
                            .padding(.top, 40)
                    }
                    Spacer()
                }
            }
            .toolbar(.hidden, for: .navigationBar)
            .toolbar {
                ToolbarItem(placement: .bottomBar) {
                    Menu {
                        Picker("Aspect Ratio", selection: $selectedRatio) {
                            ForEach(AspectRatio.allCases) { ratio in
                                Text(ratio.rawValue).tag(ratio)
                            }
                        }
                    } label: {
                        Image(systemName: "aspectratio")
                            .font(.body)
                    }
                }

                ToolbarSpacer(.flexible, placement: .bottomBar)

                ToolbarItem(placement: .bottomBar) {
                    Button {
                        hapticTrigger += 1
                        generateArt()
                    } label: {
                        Image(systemName: "sparkles")
                            .font(.body)
                    }
                    .accessibilityLabel("Generate painting")
                    .disabled(isGenerating || dcganModel == nil || esrganModel == nil)
                }

                ToolbarItem(placement: .bottomBar) {
                    Button {
                        hapticTrigger += 1
                        saveImage()
                    } label: {
                        Image(systemName: showSaveSuccess ? "checkmark" : "square.and.arrow.down")
                            .font(.body)
                    }
                    .accessibilityLabel("Save painting")
                    .disabled(generatedImage == nil || isGenerating)
                }
            }
            .sensoryFeedback(.impact, trigger: hapticTrigger)
            .onChange(of: selectedRatio) { _, _ in
                hapticTrigger += 1
            }
        }
    }

    nonisolated private func randn() -> Float {
        let u1 = Float.random(in: .leastNonzeroMagnitude...1)
        let u2 = Float.random(in: .leastNonzeroMagnitude...1)
        return sqrt(-2 * log(u1)) * cos(2 * .pi * u2)
    }

    private func generateArt() {
        guard let dcgan = dcganModel, let esrgan = esrganModel else {
            errorMessage = "Models not loaded correctly."
            return
        }

        isGenerating = true
        showSaveSuccess = false
        errorMessage = nil
        generationStatus = "Dreaming structure..."

        let ratio = selectedRatio
        DispatchQueue.global(qos: .userInitiated).async {
            do {
                // 1. DCGAN Inference
                let multiArray = try MLMultiArray(shape: [1, 100, 1, 1], dataType: .float32)
                for i in 0..<100 {
                    multiArray[i] = NSNumber(value: randn())
                }

                let dcganInput = DCGANInput(input: multiArray)
                let dcganPrediction = try dcgan.prediction(input: dcganInput)
                let basePixelBuffer = dcganPrediction.outputImage

                DispatchQueue.main.async {
                    self.generationStatus = "Hallucinating high-res details..."
                }

                // 2. Real-ESRGAN Upscaling
                let esrganInput = RealESRGANInput(inputImage: basePixelBuffer)
                let esrganPrediction = try esrgan.prediction(input: esrganInput)
                let finalPixelBuffer = esrganPrediction.outputImage

                // 3. Image Conversion & Cropping
                var cgImage: CGImage?
                VTCreateCGImageFromCVPixelBuffer(finalPixelBuffer, options: nil, imageOut: &cgImage)

                if let cgImage = cgImage {
                    let fullImage = UIImage(cgImage: cgImage)
                    let croppedImage = crop(image: fullImage, to: ratio)

                    DispatchQueue.main.async {
                        withAnimation {
                            self.generatedImage = croppedImage
                            self.isGenerating = false
                        }
                    }
                } else {
                    DispatchQueue.main.async {
                        self.errorMessage = "Failed to render image."
                        self.isGenerating = false
                    }
                }

            } catch {
                DispatchQueue.main.async {
                    self.errorMessage = "Generation failed: \(error.localizedDescription)"
                    self.isGenerating = false
                }
            }
        }
    }

    nonisolated private func crop(image: UIImage, to ratio: AspectRatio) -> UIImage {
        let originalSize = image.size
        let originalRatio = originalSize.width / originalSize.height
        let targetRatio = ratio.ratio

        if abs(originalRatio - targetRatio) < 0.01 {
            return image
        }

        var cropRect: CGRect

        if targetRatio > originalRatio {
            let newHeight = originalSize.width / targetRatio
            let yOffset = (originalSize.height - newHeight) / 2.0
            cropRect = CGRect(x: 0, y: yOffset, width: originalSize.width, height: newHeight)
        } else {
            let newWidth = originalSize.height * targetRatio
            let xOffset = (originalSize.width - newWidth) / 2.0
            cropRect = CGRect(x: xOffset, y: 0, width: newWidth, height: originalSize.height)
        }

        if let cgImage = image.cgImage?.cropping(to: cropRect) {
            return UIImage(cgImage: cgImage, scale: image.scale, orientation: image.imageOrientation)
        }

        return image
    }

    private func saveImage() {
        guard let image = generatedImage else { return }

        let imageSaver = ImageSaver { success in
            if success {
                withAnimation { showSaveSuccess = true }
                DispatchQueue.main.asyncAfter(deadline: .now() + 2) {
                    withAnimation { showSaveSuccess = false }
                }
            } else {
                errorMessage = "Failed to save image. Check permissions."
            }
        }
        imageSaver.writeToPhotoAlbum(image: image)
    }
}

class ImageSaver: NSObject {
    var completion: ((Bool) -> Void)?

    init(completion: @escaping (Bool) -> Void) {
        self.completion = completion
    }

    func writeToPhotoAlbum(image: UIImage) {
        UIImageWriteToSavedPhotosAlbum(image, self, #selector(saveCompleted), nil)
    }

    @objc func saveCompleted(_ image: UIImage, didFinishSavingWithError error: Error?, contextInfo: UnsafeRawPointer) {
        completion?(error == nil)
    }
}

#Preview {
    ContentView()
}
