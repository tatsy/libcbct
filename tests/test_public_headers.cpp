#include <libcbct.h>

#include <cmath>
#include <iostream>

int main() try {
    namespace cbct = libcbct;
    const cbct::Geometry geometry(cbct::vec2i(2, 2), cbct::vec2f(1, 1), cbct::vec3i(1, 1, 1), 100, 400);
    cbct::VolumeF32 input(2, 2, 1);
    for (auto &sample : input.elements()) {
        sample = 0.02f;
    }
    const cbct::Feldkamp fdk;
    const auto volume = fdk.reconstruct(input, geometry);
    const auto expected = 0.02 * 16 / (3 * static_cast<double>(cbct::kPi)) * 400 / std::sqrt(400 * 400 + 0.5);
    return volume.numel() == 1 && std::abs(volume(0, 0, 0) - expected) < 1e-6 ? 0 : 1;
} catch (const libcbct::VulkanUnavailable &error) {
    std::cout << error.what() << '\n';
    return 77;
}
