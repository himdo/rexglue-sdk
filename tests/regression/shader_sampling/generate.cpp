// Standalone translator check. All synthetic shader inputs are assembled here.
#include <rex/graphics/pipeline/shader/dxbc.h>
#include <rex/graphics/pipeline/shader/spirv.h>
#include <rex/string/buffer.h>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using namespace rex::graphics;

static std::vector<uint32_t> TestShader(uint32_t dim, bool registers, bool denorm, bool weights,
                                        uint32_t filter) {
  // One terminating exec, with either one fetch or two gradient writes plus fetch.
  std::vector<uint32_t> code{registers ? 0x153001u : 0x011001u, 0x2000u, 0};
  auto fetch = [&](uint32_t opcode, uint32_t src) {
    code.push_back(opcode | (src << 5) | (4u << 12) | (1u << 19) | (3u << 20) |
                   (uint32_t(denorm) << 25) | (0x24u << 26));
    code.push_back(0x688u | (0x15u << 12) | (filter << 24) | (1u << 28));
    code.push_back((dim << 14) | uint32_t(registers));
  };
  if (registers) {
    fetch(25, 1);
    fetch(26, 2);
  }
  fetch(weights ? 19 : 1, 0);
  return code;
}

template <typename Program, typename Compiler>
static bool Translate(Compiler& compiler, const std::vector<uint32_t>& code, const char* path) {
  Program program(xenos::ShaderType::kPixel, 123, code.data(), code.size(), std::endian::native);
  rex::string::StringBuffer scratch;
  program.AnalyzeUcode(scratch);
  auto* translation = program.GetOrCreateTranslation(compiler.GetDefaultPixelShaderModification(8));
  if (!compiler.TranslateAnalyzedShader(*translation))
    return false;
  auto& bytes = translation->translated_binary();
  if (bytes.size() < 32)
    return false;
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
  return out.good();
}

int main() {
  SpirvShaderTranslator spv(SpirvShaderTranslator::Features(false), false, false, false, 3, 2);
  DxbcShaderTranslator dxbc(rex::ui::GraphicsProvider::GpuVendorID::kNvidia, false, false, false,
                            true, 3, 2);
  unsigned count = 0;
  for (uint32_t dim : {0u, 1u, 2u, 3u}) {
    for (bool reg : {false, true}) {
      for (bool denorm : {false, true}) {
        for (bool weights : {false, true}) {
          if (reg && weights)
            continue;
          for (uint32_t filter : {0u, 1u, 4u, 5u, 15u}) {
            if (filter && (weights || dim != 2))
              continue;
            const auto code = TestShader(dim, reg, denorm, weights, filter);
            char name[96];
            std::snprintf(name, sizeof(name), "s%u%d%d%d_%u", dim, reg, denorm, weights, filter);
            const auto tag = std::string(name);
            if (!Translate<SpirvShader>(spv, code, (tag + ".spv").c_str()) ||
                !Translate<DxbcShader>(dxbc, code, (tag + ".dxbc").c_str())) {
              std::fprintf(stderr, "failed %s\n", name);
              return 1;
            }
            ++count;
          }
        }
      }
    }
  }
  // Three PCF neighborhoods with shared derivatives but differing tap origins.
  for (int delta : {-2, 0, 2}) {
    for (bool dynamic : {false, true}) {
      auto code = TestShader(1, false, false, false, 15);
      code[3] |= uint32_t(dynamic) << 11;
      code[4] |= 0x3fu << 12;  // Use the fetch filters.
      code[5] |= (uint32_t(delta) & 31) << 16;
      code[5] |= (uint32_t(delta) & 31) << 21;
      const auto tag = std::string("pcf") + std::to_string(delta + 2) + (dynamic ? "_rel" : "_abs");
      if (!Translate<SpirvShader>(spv, code, (tag + ".spv").c_str()) ||
          !Translate<DxbcShader>(dxbc, code, (tag + ".dxbc").c_str()))
        return 2;
      ++count;
    }
  }
  std::printf("PASS translated %u synthetic pixel shaders on each backend\n", count);
  return 0;
}