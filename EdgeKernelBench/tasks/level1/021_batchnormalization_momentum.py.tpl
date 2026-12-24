# EdgeKernelBench licensing
# SPDX-License-Identifier: Apache-2.0
# Modified for EdgeKernelBench: task extraction and scenario parameterization.
# Licensing notices updated 2026-10-06.
# Upstream license: LICENSES/zeezou-isee--MobileKernelBench_git/LICENSE.txt
# Scope and attribution: LICENSE_SCOPE.md and THIRD_PARTY_NOTICES.md.
# End licensing notice

"""Canonical EdgeKernelBench task: batchnormalization_momentum.

Workload parameters are supplied through a scenario profile."""
TASK_METADATA = {'task_id': 'ekb_l1_021_batchnormalization_momentum',
 'level': 1,
 'name': 'batchnormalization_momentum',
 'scenario_tags': ['mobile_personal', 'smart_aiot', 'embodied_robotics'],
 'operator_tags': ['normalization'],
 'semantic_references': [{'url': 'https://github.com/zeezou-isee/MobileKernelBench_git/blob/main/dataset/Mobilekernelbench/Normalization/BatchNormalization_momentum.py',
                          'symbol': 'BatchNormalization_momentum'}],
 'summary': 'Inference batch normalization. Momentum affects training updates only.'}
import torch
import torch.nn as nn

class Model(nn.Module):

    def __init__(self, num_features: int, momentum: float=0.1):
        super(Model, self).__init__()
        self.bn = nn.BatchNorm2d(num_features=num_features, momentum=momentum)
        # Keep inference statistics and affine parameters distinct across channels.
        with torch.no_grad():
            self.bn.weight.uniform_(0.7, 1.3)
            self.bn.bias.uniform_(-0.2, 0.2)
            self.bn.running_mean.uniform_(-0.35, 0.5)
            self.bn.running_var.uniform_(0.5, 1.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(x)
batch_size = __EKB_PARAM_batch_size__
features = __EKB_PARAM_features__
dim1 = __EKB_PARAM_dim1__
dim2 = __EKB_PARAM_dim2__
momentum = __EKB_PARAM_momentum__

def get_inputs():
    x = torch.rand(batch_size, features, dim1, dim2)
    return [x]

def get_init_inputs():
    return [features, momentum]
