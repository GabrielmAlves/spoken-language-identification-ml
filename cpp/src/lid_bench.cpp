#include "classifier.hpp"
#include "log_mel.hpp"
#include "wav.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start, Clock::time_point end) {
	return std::chrono::duration<double, std::milli>(end - start).count();
}

struct Stats {
	double mean = 0.0;
	double p50 = 0.0;
	double p95 = 0.0;
};

Stats summarize(std::vector<double> values) {
	std::sort(values.begin(), values.end());
	auto rank = [&](double p) {
		const auto idx = static_cast<size_t>(std::ceil(p * static_cast<double>(values.size()))) - 1;
		return values[std::min(idx, values.size() - 1)];
	};
	Stats s;
	s.mean = std::accumulate(values.begin(), values.end(), 0.0) / static_cast<double>(values.size());
	s.p50 = rank(0.50);
	s.p95 = rank(0.95);
	return s;
}

std::string read_field(const std::string& file, const std::string& key) {
	std::ifstream in(file);
	std::string line;
	while (std::getline(in, line)) {
		if (line.rfind(key, 0) == 0) {
			const auto colon = line.find(':');
			auto value = line.substr(colon + 1);
			value.erase(0, value.find_first_not_of(" \t"));
			return value;
		}
	}
	return "?";
}

int main(int argc, char** argv) {
	const auto process_start = Clock::now();
	if (argc < 3) {
		std::cerr << "uso: " << argv[0] << " <pasta_modelo> <arquivo.wav> [--runs N] [--threads N] [--csv arquivo]\n";
		return 2;
	}
	try {
		const fs::path model_dir = argv[1];
		const fs::path wav = argv[2];
		int runs = 200;
		int threads = 0;
		fs::path csv;
		for (int a = 3; a < argc; ++a) {
			const std::string arg = argv[a];
			if (a + 1 >= argc) {
				throw std::runtime_error("faltou o valor de " + arg);
			}
			if (arg == "--runs") {
				runs = std::stoi(argv[++a]);
			} else if (arg == "--threads") {
				threads = std::stoi(argv[++a]);
			} else if (arg == "--csv") {
				csv = argv[++a];
			} else {
				throw std::runtime_error("opção desconhecida: " + arg);
			}
		}
		if (runs < 1) {
			throw std::runtime_error("--runs deve ser pelo menos 1");
		}
		const fs::path model_path = model_dir / "lid_cnn.onnx";

		const auto t_load0 = Clock::now();
		lid::Classifier classifier(model_path, threads);
		const auto t_load1 = Clock::now();
		const lid::LogMel log_mel;
		const auto t_load2 = Clock::now();
		const int sample_rate = log_mel.config().sample_rate;

		const auto samples_first = lid::read_wav(wav, sample_rate);
		const auto features_first = log_mel(samples_first);
		const auto logits_first = classifier.logits(features_first.data(), 1);
		const auto t_first = Clock::now();

		std::vector<double> read_ms, mel_ms, run_ms, total_ms;
		for (int r = 0; r < runs; ++r) {
			const auto t0 = Clock::now();
			const auto samples = lid::read_wav(wav, sample_rate);
			const auto t1 = Clock::now();
			const auto features = log_mel(samples);
			const auto t2 = Clock::now();
			const auto logits = classifier.logits(features.data(), 1);
			const auto t3 = Clock::now();
			read_ms.push_back(elapsed_ms(t0, t1));
			mel_ms.push_back(elapsed_ms(t1, t2));
			run_ms.push_back(elapsed_ms(t2, t3));
			total_ms.push_back(elapsed_ms(t0, t3));
		}

		const double session_ms = elapsed_ms(t_load0, t_load1);
		const double tables_ms = elapsed_ms(t_load1, t_load2);
		const double cold_ms = elapsed_ms(process_start, t_first);
		const double first_ms = elapsed_ms(t_load2, t_first);
		const std::string cpu = read_field("/proc/cpuinfo", "model name");
		const std::string peak_rss = read_field("/proc/self/status", "VmHWM");
		const auto model_mib = static_cast<double>(fs::file_size(model_path)) / (1024.0 * 1024.0);
		const Stats read_s = summarize(read_ms);
		const Stats mel_s = summarize(mel_ms);
		const Stats run_s = summarize(run_ms);
		const Stats total_s = summarize(total_ms);

		std::cout << std::fixed << std::setprecision(2);
		std::cout << "CPU: " << cpu << " (" << std::thread::hardware_concurrency() << " threads lógicas)\n";
		std::cout << "compilador: " << __VERSION__ << " | ONNX Runtime " << Ort::GetVersionString() << "\n";
		std::cout << "modelo: " << model_path.string() << " (" << model_mib << " MiB) | intra-op threads: " << (threads > 0 ? std::to_string(threads) : "padrão") << "\n";
		std::cout << "áudio: " << wav.string() << " (" << static_cast<double>(samples_first.size()) / sample_rate << " s)\n\n";
		std::cout << "cold start (início do processo -> primeiro resultado): " << cold_ms << " ms\n";
		std::cout << "  criação da sessão ORT: " << session_ms << " ms | tabelas DFT/Mel: " << tables_ms << " ms | primeira inferência completa: " << first_ms << " ms\n";
		std::cout << "pico de memória (VmHWM): " << peak_rss << "\n\n";
		std::cout << "latência aquecida, batch 1, " << runs << " repetições (ms):\n";
		std::cout << "  etapa            média      p50      p95\n";
		auto row = [](const std::string& name, const Stats& s) {
			std::cout << "  " << std::left << std::setw(14) << name << std::right << std::setw(8) << s.mean << std::setw(9) << s.p50 << std::setw(9) << s.p95 << "\n";
		};
		row("leitura wav", read_s);
		row("log-Mel", mel_s);
		row("Session::Run", run_s);
		row("total", total_s);

		if (!csv.empty()) {
			const bool header = !fs::exists(csv);
			std::ofstream out(csv, std::ios::app);
			if (header) {
				out << "threads,runs,cold_start_ms,session_ms,tables_ms,first_ms,read_p50,read_p95,mel_p50,mel_p95,run_p50,run_p95,total_mean,total_p50,total_p95,peak_rss,model_mib\n";
			}
			out << std::fixed << std::setprecision(3) << threads << "," << runs << "," << cold_ms << "," << session_ms << "," << tables_ms << "," << first_ms << ","
				<< read_s.p50 << "," << read_s.p95 << "," << mel_s.p50 << "," << mel_s.p95 << "," << run_s.p50 << "," << run_s.p95 << ","
				<< total_s.mean << "," << total_s.p50 << "," << total_s.p95 << ",\"" << peak_rss << "\"," << model_mib << "\n";
		}
		return logits_first.empty() ? 1 : 0;
	} catch (const std::exception& e) {
		std::cerr << "erro: " << e.what() << "\n";
		return 1;
	}
}
