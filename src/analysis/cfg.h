// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#pragma once

// Basic-block CFG and per-opcode storage-type hints.

#include "dxbc/decoder.h"

#include <cstdint>
#include <vector>

namespace dxbc2hlsl::analysis {

constexpr uint8_t FLAG_F = 1;
constexpr uint8_t FLAG_U = 2;
constexpr uint8_t FLAG_S = 4;
constexpr uint8_t FLAG_B = 8;
constexpr uint8_t FLAG_MF = 16;
constexpr uint8_t FLAG_MI = 32;
constexpr uint8_t FLAG_MU = 64;

struct OpTypeHints {
  uint8_t def_flags = 0;         // bitmask: kF/kU/kS/kB/kMF/kMI/kMU
  uint8_t use_flags = 0;         // for normal source operands
  bool is_copy = false;          // mov / movc data lanes propagate carrier bits
  bool is_bool_cond_op = false;  // if / breakc / continuec / retc / discard / callc
  bool is_mov_c = false;
  bool is_cmp = false;
};

struct BasicBlock {
  uint32_t start = 0;  // inclusive instIdx
  uint32_t end = 0;    // exclusive instIdx
  std::vector<uint32_t> succ;
  std::vector<uint32_t> pred;
};

struct Cfg {
  std::vector<BasicBlock> blocks;
  std::vector<uint32_t> inst_to_block;
};

uint8_t MinPrecToFlag(dxbc::MinPrecision mp);
bool IsTiledStatusOpcode(dxbc::Opcode op);
bool IsTwoDestOpcode(dxbc::Opcode op);
bool IsMultiLaneReadOpcode(dxbc::Opcode op);
uint32_t NumDestOperands(const dxbc::Instruction& inst);
uint8_t MaskForOperandWrite(const dxbc::Operand& op);
uint8_t ReadLaneMaskForOperand(const dxbc::Operand& op, uint8_t dst_mask,
                               bool scalar_op);
OpTypeHints ClassifyOpcode(dxbc::Opcode op);
bool InstructionReadsFrom(const dxbc::Instruction& inst, uint32_t reg,
                          uint8_t lane);
bool InstructionWritesTo(const dxbc::Instruction& inst, uint32_t reg,
                         uint8_t lane);

Cfg BuildCfg(const std::vector<dxbc::Instruction>& insts);

}  // namespace dxbc2hlsl::analysis
