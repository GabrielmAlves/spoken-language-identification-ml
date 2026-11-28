#include "classifier.hpp"
#include "log_mel.hpp"
#include "util.hpp"
#include "wav.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

int main(int argc, char** argv) {
	if (argc < 5) {
		std::cerr << "uso: " << argv[0] << " <pasta_modelo> <raiz_fleurs> <manifesto.csv> <saida.bin> [--snr dB] [--seed N] [--batch N]\n";
		std::cerr << "grava os logits float32 [n_clipes, n_classes] na ordem do manifesto\n";
		return 2;
	}
	try {
		const fs::path model_dir = argv[1];
		const fs::path root = argv[2];
		const fs::path manifest = argv[3];
		const fs::path out_path = argv[4];
		bool noisy = false;
		double snr_db = 0.0;
		unsigned long long seed = 0;
		size_t batch = 32;
		for (int a = 5; a < argc; ++a) {
			const std::string arg = argv[a];
			if (a + 1 >= argc) {
				throw std::runtime_error("faltou o valor de " + arg);
			}
			if (arg == "--snr") {
				noisy = true;
				snr_db = std::stod(argv[++a]);
			} else if (arg == "--seed") {
				seed = std::stoull(argv[++a]);
			} else if (arg == "--batch") {
				batch = std::stoul(argv[++a]);
			} else {
				throw std::runtime_error("opção desconhecida: " + arg);
			}
		}
		if (batch == 0) {
			throw std::runtime_error("--batch deve ser maior que zero");
		}

		const std::vector<std::string> paths = lid::read_csv_column(manifest, "path");
		lid::Classifier classifier(model_dir / "lid_cnn.onnx");
		const lid::LogMel log_mel;
		const auto& config = log_mel.config();
		if (classifier.n_mels() != config.n_mels || classifier.n_frames() != config.n_frames()) {
			throw std::runtime_error("o modelo espera outro tamanho de log-Mel");
		}
		std::cerr << paths.size() << " clipes de " << manifest.string();
		if (noisy) {
			std::cerr << " | ruído branco SNR " << snr_db << " dB, semente " << seed;
		}
		std::cerr << "\n";

		std::vector<float> logits;
		logits.reserve(paths.size() * classifier.n_classes());
		std::vector<float> features;
		for (size_t start = 0; start < paths.size(); start += batch) {
			const size_t end = std::min(paths.size(), start + batch);
			features.clear();
			for (size_t i = start; i < end; ++i) {
				auto samples = lid::read_wav(root / paths[i], config.sample_rate);
				if (noisy) {
					lid::add_white_noise(samples, snr_db, seed * 1000003ULL + i);
				}
				const auto clip = log_mel(samples);
				features.insert(features.end(), clip.begin(), clip.end());
			}
			const auto out = classifier.logits(features.data(), static_cast<int64_t>(end - start));
			logits.insert(logits.end(), out.begin(), out.end());
			if (end % 512 < batch || end == paths.size()) {
				std::cerr << "  " << end << "/" << paths.size() << "\n";
			}
		}

		if (out_path.has_parent_path()) {
			fs::create_directories(out_path.parent_path());
		}
		std::ofstream out(out_path, std::ios::binary);
		if (!out) {
			throw std::runtime_error("não foi possível gravar " + out_path.string());
		}
		out.write(reinterpret_cast<const char*>(logits.data()), static_cast<std::streamsize>(logits.size() * sizeof(float)));
		std::cerr << "logits [" << paths.size() << ", " << classifier.n_classes() << "] gravados em " << out_path.string() << "\n";
		return 0;
	} catch (const std::exception& e) {
		std::cerr << "erro: " << e.what() << "\n";
		return 1;
	}
}
