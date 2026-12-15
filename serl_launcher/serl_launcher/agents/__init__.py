from .continuous.bc import BCAgent
from .continuous.flow_matching_bc import FlowMatchingBCAgent
from .continuous.sac import SACAgent
from .continuous.sac_hybrid_single import SACAgentHybridSingleArm
from .continuous.sac_hybrid_dual import SACAgentHybridDualArm

agents = {
    "bc": BCAgent,
    "flow_matching_bc": FlowMatchingBCAgent,
    "sac": SACAgent,
    "sac_hybrid_single": SACAgentHybridSingleArm,
    "sac_hybrid_dual": SACAgentHybridDualArm,
}
