#include "arch/arch_hooks.h"
#include "kern/registry.h"

namespace vx::arch {

const char* pack_name() { return "ampere"; }

void register_arch_pack_entries(vx::kern::Registry& /*reg*/) {
  // Phase 0 scaffold: AmpereXceed (sm_80 GA100: A100 40/80GB & Fully-Unlocked CMP 170HX 64/80GB).
  // Phase 2/3 will register Ampere-tuned m16n8k16 / m16n8k32 / FITQ-IMMA / co-located DMTP costs,
  // and Phase 4 will register native CardMatch{8, 0} Precision::Exact entries once CPU FP32
  // reference KL <= 0.001 gates are verified on physical A100 hardware.
}

}  // namespace vx::arch
