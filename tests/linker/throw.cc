#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
struct Guard { const char* n; ~Guard() { std::cout << "unwound " << n << "\n"; } };
template <typename T> T thrower(T x) { Guard g{"thrower"}; if (x > 2) throw std::runtime_error("too big " + std::to_string(x)); return x; }
static std::map<std::string, int> table{{"a", 1}, {"b", 2}};
int main() {
    try { Guard g{"main"}; thrower(1); thrower(3.5); } catch (const std::exception& e) { std::cout << "caught " << e.what() << "\n"; }
    try { table.at("zz"); } catch (const std::out_of_range&) { std::cout << "out of range\n"; }
    try { throw 42; } catch (int i) { std::cout << "int " << i << " " << table["b"] << std::endl; }
    return 3;
}
