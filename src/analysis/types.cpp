// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "analysis/types_internal.h"

#include <algorithm>
#include <limits>
#include <numeric>

namespace dxbc2hlsl::analysis {

namespace {

struct UnionFind {
  std::vector<uint32_t> parent;
  explicit UnionFind(size_t n) : parent(n) {
    std::iota(parent.begin(), parent.end(), 0u);
  }
  uint32_t Find(uint32_t x) {
    while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  }
  void Union(uint32_t a, uint32_t b) {
    a = Find(a);
    b = Find(b);
    if (a != b) parent[b] = a;
  }
};

ValueType ExpectedInputOrOutputType(const dxbc::Operand& op,
                                    const ShaderLayout& layout,
                                    const SignatureLayout& sigs) {
  switch (op.type) {
    case dxbc::OperandType::Input: {
      const uint8_t lane =
          op.numComponents == 1 ? 0 : (op.selMode == dxbc::OperandSelectionMode::Select1
                                           ? op.swizzle[0]
                                           : op.SourceLane(0));
      if (const auto* f = sigs.FindInput(op.Reg(), lane)) return f->type;
      return ValueType::Float32;
    }
    case dxbc::OperandType::Output: {
      const uint8_t lane =
          op.numComponents == 1 ? 0 : (op.selMode == dxbc::OperandSelectionMode::Mask
                                           ? (op.writeMask & 1 ? 0 : op.writeMask & 2 ? 1 : op.writeMask & 4 ? 2 : 3)
                                           : op.SourceLane(0));
      if (const auto* f = sigs.FindOutput(op.Reg(), lane)) return f->type;
      return ValueType::Float32;
    }
    case dxbc::OperandType::InputThreadId:
    case dxbc::OperandType::InputThreadGroupId:
    case dxbc::OperandType::InputThreadIdInGroup:
    case dxbc::OperandType::InputThreadIdInGroupFlattened:
    case dxbc::OperandType::InputCoverageMask:
    case dxbc::OperandType::InputPrimitiveId:
    case dxbc::OperandType::InputGsInstanceId:
    case dxbc::OperandType::OutputControlPointId:
    case dxbc::OperandType::InputForkInstanceId:
    case dxbc::OperandType::InputJoinInstanceId:
    case dxbc::OperandType::InnerCoverage:
    case dxbc::OperandType::ThisPointer:
    case dxbc::OperandType::OutputCoverageMask:
    case dxbc::OperandType::OutputStencilRef:
      return ValueType::Uint32;
    case dxbc::OperandType::IndexableTemp:
      if (const auto* x = layout.FindIndexableTemp(op.Reg())) {
        return x->storageType;
      }
      return ValueType::Float32;
    case dxbc::OperandType::ImmediateConstantBuffer:
      return layout.icbStorageType;
    case dxbc::OperandType::OutputDepth:
    case dxbc::OperandType::OutputDepthGreaterEqual:
    case dxbc::OperandType::OutputDepthLessEqual:
      return ValueType::Float32;
    default:
      return ValueType::Unknown;
  }
}

PhaseTypeInfo AnalyzePhase(const dxbc::DecodedShader& shader,
                           const dxbc::Phase& phase,
                           const ShaderLayout& layout,
                           const SignatureLayout& sigs,
                           uint32_t maxTemps, Mode mode) {
  PhaseTypeInfo info;
  const uint32_t n = static_cast<uint32_t>(phase.insts.size());
  const uint32_t tempCount = std::max(phase.tempCount, maxTemps);
  info.instCount = n;
  info.tempBankUsed.assign(tempCount, 0);
  info.tempBankPrecise.assign(tempCount, 0);
  info.defBank.assign(static_cast<size_t>(n) * 8u, StorageBank::Float32);
  info.useBank.assign(static_cast<size_t>(n) * 32u, StorageBank::Float32);
  info.fusedDefSkip.assign(n, 0);
  info.instHasFusedUse.assign(n, 0);
  info.madNeedsPrecise.assign(n, 0);

  if (n == 0 || tempCount == 0) return info;

  for (const auto& decl : phase.decls) {
    if (decl.opcode == dxbc::Opcode::DclInterface ||
        decl.opcode == dxbc::Opcode::DclFunctionBody) {
      info.hasSubroutines = true;
      break;
    }
  }
  if (!info.hasSubroutines) {
    for (const auto& inst : phase.insts) {
      if (inst.opcode == dxbc::Opcode::Label ||
          inst.opcode == dxbc::Opcode::InterfaceCall) {
        info.hasSubroutines = true;
        break;
      }
    }
  }

  const Cfg cfg = BuildCfg(phase.insts);
  const uint32_t numBlocks = static_cast<uint32_t>(cfg.blocks.size());
  const uint32_t numLanes = tempCount * 4u;

  constexpr uint32_t kInvalidId = std::numeric_limits<uint32_t>::max();
  std::vector<TypeDefRec> defs;
  defs.reserve(static_cast<size_t>(n) * 2u);
  std::vector<std::vector<uint32_t>> laneDefs(numLanes);
  std::vector<uint32_t> defIdTable(static_cast<size_t>(n) * 8u, kInvalidId);

  // Step 1: Collect all temp defs in ascending instIdx order.
  for (uint32_t i = 0; i < n; ++i) {
    const auto& inst = phase.insts[i];
    const uint32_t numDst = NumDestOperands(inst);
    const auto hints = ClassifyOpcode(inst.opcode);
    const uint32_t blk = cfg.instToBlock[i];
    for (uint32_t d = 0; d < numDst; ++d) {
      const auto& dst = inst.operands[d];
      const uint8_t mask = MaskForOperandWrite(dst);
      for (uint8_t c = 0; c < 4; ++c) {
        if ((mask & (1u << c)) == 0) continue;
        TypeDefRec dr;
        dr.instIdx = i;
        dr.blockIdx = blk;
        dr.dstSlot = static_cast<uint8_t>(d);
        dr.reg = dst.Reg();
        dr.lane = c;
        dr.flags = hints.defFlags;
        if (d == 0 && dst.minPrecision != dxbc::MinPrecision::Default) {
          dr.flags = MinPrecToFlag(dst.minPrecision);
        }
        dr.isPrecise = (inst.preciseMask & (1u << c)) != 0;
        dr.isCmp = hints.isCmp;

        if (d == 1 && IsTiledStatusOpcode(inst.opcode)) {
          dr.flags = kU;
          dr.hasRawBits = true;
          dr.isCmp = false;
        } else if (inst.opcode == dxbc::Opcode::Mov && inst.numOperands >= 2) {
          const auto& src = inst.operands[1];
          if (src.type == dxbc::OperandType::Immediate32) {
            const uint32_t bits = src.imm32[src.SourceLane(c)];
            if (IsSubnormalOrRawIntBits(bits)) {
              dr.flags |= kU;
              dr.hasRawBits = true;
            } else if (bits != 0u) {
              dr.flags |= kF;
            }
          } else {
            const auto st = ExpectedInputOrOutputType(src, layout, sigs);
            if (st == ValueType::Uint32 || st == ValueType::Min16Uint) {
              dr.flags |= kU;
              dr.hasRawBits = true;
            } else if (st == ValueType::Sint32 || st == ValueType::Min16Int) {
              dr.flags |= kS;
              dr.hasRawBits = true;
            } else if (st == ValueType::Float32 || st == ValueType::Min16Float) {
              dr.flags |= kF;
            }
          }
        } else if (inst.opcode == dxbc::Opcode::MovC && inst.numOperands >= 4) {
          for (uint32_t si = 2; si <= 3; ++si) {
            const auto& src = inst.operands[si];
            if (src.type == dxbc::OperandType::Immediate32) {
              const uint32_t bits = src.imm32[src.SourceLane(c)];
              if (IsSubnormalOrRawIntBits(bits)) {
                dr.flags |= kU;
                dr.hasRawBits = true;
              } else if (bits != 0u) {
                dr.flags |= kF;
              }
            }
          }
        } else if (inst.opcode == dxbc::Opcode::ResInfo) {
          if (inst.resInfoReturn == dxbc::ResInfoReturnType::Uint) {
            dr.flags = kU;
            dr.hasRawBits = true;
          } else {
            dr.flags = kF;
          }
        } else if (inst.opcode == dxbc::Opcode::SampleInfo) {
          if ((inst.rawToken & 0x800u) != 0) {
            dr.flags = kU;
            dr.hasRawBits = true;
          } else {
            dr.flags = kF;
          }
        } else if (inst.opcode == dxbc::Opcode::Ld ||
                   inst.opcode == dxbc::Opcode::LdMs ||
                   inst.opcode == dxbc::Opcode::LdS ||
                   inst.opcode == dxbc::Opcode::LdMsS) {
          dxbc::ReturnType rt = dxbc::ReturnType::Float;
          for (uint32_t oi = 1; oi < inst.numOperands; ++oi) {
            if (inst.operands[oi].type == dxbc::OperandType::Resource) {
              if (const auto* srv = layout.FindSrv(inst.operands[oi].Reg())) {
                rt = srv->returnType;
              }
              break;
            }
          }
          if (rt == dxbc::ReturnType::Uint) {
            dr.flags = kU;
            dr.hasRawBits = true;
          } else if (rt == dxbc::ReturnType::Sint) {
            dr.flags = kS;
            dr.hasRawBits = true;
          } else {
            dr.flags = kF;
          }
        } else if (inst.opcode == dxbc::Opcode::LdUavTyped ||
                   inst.opcode == dxbc::Opcode::LdUavTypedS) {
          dxbc::ReturnType rt = dxbc::ReturnType::Float;
          for (uint32_t oi = 1; oi < inst.numOperands; ++oi) {
            if (inst.operands[oi].type == dxbc::OperandType::UnorderedAccessView) {
              if (const auto* uav = layout.FindUav(inst.operands[oi].Reg())) {
                rt = uav->returnType;
              }
              break;
            }
          }
          if (rt == dxbc::ReturnType::Uint) {
            dr.flags = kU;
            dr.hasRawBits = true;
          } else if (rt == dxbc::ReturnType::Sint) {
            dr.flags = kS;
            dr.hasRawBits = true;
          } else {
            dr.flags = kF;
          }
        } else if (inst.opcode == dxbc::Opcode::LdStructured ||
                   inst.opcode == dxbc::Opcode::LdStructuredS) {
          bool isIntElem = true;
          if (inst.numOperands >= 4 &&
              inst.operands[3].type == dxbc::OperandType::Resource) {
            if (const auto* srv = layout.FindSrv(inst.operands[3].Reg())) {
              if (srv->rdefStruct && !srv->rdefStruct->vars.empty()) {
                CBufferMemberRef ref;
                const uint32_t off = inst.operands[2].type == dxbc::OperandType::Immediate32
                                         ? inst.operands[2].imm32[0] + c * 4u
                                         : 0u;
                if (ResolveCBufferMemberAtByteOffset(*srv->rdefStruct, off, ref)) {
                  isIntElem = (ref.baseType == ValueType::Uint32 ||
                               ref.baseType == ValueType::Sint32);
                }
              }
            }
          }
          dr.flags = isIntElem ? kU : kF;
          dr.hasRawBits = isIntElem;
        } else if (inst.opcode == dxbc::Opcode::LdRaw ||
                   inst.opcode == dxbc::Opcode::LdRawS ||
                   inst.opcode == dxbc::Opcode::F32toF16 ||
                   inst.opcode == dxbc::Opcode::DAdd ||
                   inst.opcode == dxbc::Opcode::DMul ||
                   inst.opcode == dxbc::Opcode::DMin ||
                   inst.opcode == dxbc::Opcode::DMax ||
                   inst.opcode == dxbc::Opcode::DDiv ||
                   inst.opcode == dxbc::Opcode::DRcp ||
                   inst.opcode == dxbc::Opcode::DFma ||
                   inst.opcode == dxbc::Opcode::DMov ||
                   inst.opcode == dxbc::Opcode::DMovC ||
                   inst.opcode == dxbc::Opcode::FtoD ||
                   inst.opcode == dxbc::Opcode::ItoD ||
                   inst.opcode == dxbc::Opcode::UtoD ||
                   hints.defFlags == kU || hints.defFlags == kS) {
          dr.hasRawBits = true;
        }

        const uint32_t id = static_cast<uint32_t>(defs.size());
        defs.push_back(dr);
        if (dr.reg < tempCount && dr.lane < 4u) {
          laneDefs[static_cast<size_t>(dr.reg) * 4u + dr.lane].push_back(id);
          defIdTable[DefSlotIdx(i, d, c)] = id;
        }
      }
    }
  }

  // Step 2: Single linear pass collecting all temp uses; resolve local/single-def
  // immediately and queue only upward-exposed multi-def uses for bitset dataflow.
  std::vector<TypeUseRec> uses;
  uses.reserve(static_cast<size_t>(n) * 3u);
  std::vector<uint32_t> curDef(numLanes, kInvalidId);
  std::vector<uint32_t> touchedLanes;
  touchedLanes.reserve(64);
  std::vector<std::vector<uint32_t>> upwardUses(numLanes);

  for (uint32_t b = 0; b < numBlocks; ++b) {
    const auto& blk = cfg.blocks[b];
    for (uint32_t i = blk.start; i < blk.end; ++i) {
      const auto& inst = phase.insts[i];
      const uint32_t numDst = NumDestOperands(inst);
      const uint8_t dstMask = [&]() -> uint8_t {
        if (numDst == 0) return 0xFu;
        uint8_t m = MaskForOperandWrite(inst.operands[0]);
        if (numDst > 1) m |= MaskForOperandWrite(inst.operands[1]);
        return m;
      }();
      const auto hints = ClassifyOpcode(inst.opcode);
      const bool scalarOp =
          hints.isBoolCondOp || inst.opcode == dxbc::Opcode::Switch;
      const bool isMultiLaneOp = IsMultiLaneReadOpcode(inst.opcode);

      auto recordTempUse = [&](uint32_t opIdx, const dxbc::Operand& op,
                               uint8_t readMask, uint8_t useFlags,
                               bool boolOnly, bool rawBits,
                               bool isRel = false, uint32_t relDim = 0) {
        if (op.type != dxbc::OperandType::Temp) return;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((readMask & (1u << c)) == 0) continue;
          if (op.Reg() >= tempCount) continue;
          const uint32_t l = op.Reg() * 4u + c;
          if (l >= numLanes) continue;
          TypeUseRec ur;
          ur.instIdx = i;
          ur.blockIdx = b;
          ur.opIdx = static_cast<uint8_t>(opIdx);
          ur.reg = op.Reg();
          ur.lane = c;
          ur.flags = useFlags;
          ur.boolOnlyUse = boolOnly;
          ur.wantsRawBits = rawBits;
          ur.isRelIndex = isRel;
          ur.relDim = static_cast<uint8_t>(relDim);

          const uint32_t useIdx = static_cast<uint32_t>(uses.size());
          if (curDef[l] != kInvalidId) {
            ur.reachingDefs.push_back(curDef[l]);
            defs[curDef[l]].useCount++;
          } else if (laneDefs[l].size() == 1 ||
                     (info.hasSubroutines && !laneDefs[l].empty())) {
            ur.reachingDefs.push_back(laneDefs[l][0]);
            defs[laneDefs[l][0]].useCount++;
          } else if (laneDefs[l].size() > 1) {
            upwardUses[l].push_back(useIdx);
          }
          uses.push_back(std::move(ur));
        }
      };

      for (uint32_t opIdx = numDst; opIdx < inst.numOperands; ++opIdx) {
        const auto& src = inst.operands[opIdx];
        uint8_t readMask = ReadLaneMaskForOperand(
            src, isMultiLaneOp ? 0xFu : (dstMask == 0 ? 0xFu : dstMask),
            scalarOp || (hints.isMovC && opIdx == 1 && dstMask != 0xFu &&
                         src.selMode == dxbc::OperandSelectionMode::Select1));
        if (inst.opcode == dxbc::Opcode::StoreRaw ||
            inst.opcode == dxbc::Opcode::StoreStructured ||
            inst.opcode == dxbc::Opcode::StoreUavTyped) {
          readMask = ReadLaneMaskForOperand(src, 0xFu, false);
        }
        uint8_t uFlags = hints.useFlags;
        bool boolOnly = hints.isBoolCondOp;
        bool rawBits = (hints.useFlags == kU || hints.useFlags == kS);

        if (hints.isMovC && opIdx == 1) {
          uFlags = kB;
          boolOnly = true;
          rawBits = false;
        } else if (inst.opcode == dxbc::Opcode::Mov && numDst > 0) {
          const auto dt = ExpectedInputOrOutputType(inst.operands[0], layout, sigs);
          if (dt == ValueType::Uint32 || dt == ValueType::Min16Uint) {
            uFlags = kU;
            rawBits = true;
          } else if (dt == ValueType::Sint32 || dt == ValueType::Min16Int) {
            uFlags = kS;
            rawBits = true;
          } else if (dt == ValueType::Float32 || dt == ValueType::Min16Float) {
            uFlags = kF;
          }
        }
        if (src.minPrecision != dxbc::MinPrecision::Default) {
          uFlags = MinPrecToFlag(src.minPrecision);
          rawBits = false;
        }
        if (inst.opcode == dxbc::Opcode::StoreRaw ||
            inst.opcode == dxbc::Opcode::StoreStructured ||
            inst.opcode == dxbc::Opcode::Switch) {
          uFlags = kU;
          rawBits = true;
        }
        recordTempUse(opIdx, src, readMask, uFlags, boolOnly, rawBits);

        for (uint32_t d = 0; d < src.indexDims && d < 3; ++d) {
          const int32_t ridx = src.indices[d].relOperandIdx;
          if (ridx >= 0 && static_cast<size_t>(ridx) < shader.relativeOperands.size()) {
            const auto& relOp = shader.relativeOperands[ridx];
            if (relOp.type == dxbc::OperandType::Temp) {
              const uint8_t rm = ReadLaneMaskForOperand(relOp, 1u, true);
              recordTempUse(opIdx, relOp, rm, kU, false, true, true, d);
            }
          }
        }
      }
      for (uint32_t di = 0; di < numDst; ++di) {
        const auto& dst = inst.operands[di];
        for (uint32_t d = 0; d < dst.indexDims && d < 3; ++d) {
          const int32_t ridx = dst.indices[d].relOperandIdx;
          if (ridx >= 0 && static_cast<size_t>(ridx) < shader.relativeOperands.size()) {
            const auto& relOp = shader.relativeOperands[ridx];
            if (relOp.type == dxbc::OperandType::Temp) {
              const uint8_t rm = ReadLaneMaskForOperand(relOp, 1u, true);
              recordTempUse(di, relOp, rm, kU, false, true, true, d);
            }
          }
        }
      }

      for (uint32_t d = 0; d < numDst; ++d) {
        const auto& dst = inst.operands[d];
        const uint8_t mask = MaskForOperandWrite(dst);
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          const uint32_t id = defIdTable[DefSlotIdx(i, d, c)];
          if (id != kInvalidId && dst.Reg() < tempCount) {
            const uint32_t l = dst.Reg() * 4u + c;
            if (l < numLanes) {
              if (curDef[l] == kInvalidId) touchedLanes.push_back(l);
              curDef[l] = id;
            }
          }
        }
      }
    }
    for (uint32_t l : touchedLanes) curDef[l] = kInvalidId;
    touchedLanes.clear();
  }

  // Step 3: Flat-bitset reaching definitions & narrow Op::Mad precise guard.
  SolveReachingDefsAndMadPrecise(phase, cfg, numLanes, laneDefs, upwardUses,
                                  defs, uses, info);

  // Step 4: Union reaching defs per use into live-range Webs.
  UnionFind uf(defs.size());
  if (info.hasSubroutines) {
    for (uint32_t l = 0; l < numLanes; ++l) {
      for (size_t k = 1; k < laneDefs[l].size(); ++k) {
        uf.Union(laneDefs[l][0], laneDefs[l][k]);
      }
    }
  } else {
    for (const auto& u : uses) {
      for (size_t k = 1; k < u.reachingDefs.size(); ++k) {
        uf.Union(u.reachingDefs[0], u.reachingDefs[k]);
      }
    }
  }

  struct WebInfo {
    uint8_t defFlags = 0;
    uint8_t useFlags = 0;
    bool hasRawBits = false;
    bool anyNonBoolUse = false;
    bool allDefsCmp = true;
    bool hasAnyDef = false;
    bool hasAnyUse = false;
    bool isPrecise = false;
  };
  std::vector<WebInfo> webs(defs.size());
  for (uint32_t d = 0; d < defs.size(); ++d) {
    auto& w = webs[uf.Find(d)];
    w.hasAnyDef = true;
    w.defFlags |= defs[d].flags;
    w.hasRawBits |= defs[d].hasRawBits;
    w.isPrecise |= defs[d].isPrecise;
    if (!defs[d].isCmp) w.allDefsCmp = false;
  }
  for (const auto& u : uses) {
    if (u.reachingDefs.empty()) continue;
    auto& w = webs[uf.Find(u.reachingDefs[0])];
    w.hasAnyUse = true;
    w.useFlags |= u.flags;
    if (!u.boolOnlyUse) w.anyNonBoolUse = true;
    if (u.wantsRawBits) w.hasRawBits = true;
  }

  bool propChanged = true;
  int propIter = 0;
  while (propChanged && propIter < 16) {
    propChanged = false;
    ++propIter;
    for (const auto& u : uses) {
      if (u.reachingDefs.empty()) continue;
      const auto& inst = phase.insts[u.instIdx];
      const auto hints = ClassifyOpcode(inst.opcode);
      if (!hints.isCopy) continue;
      if (hints.isMovC && u.opIdx == 1) continue;
      const auto& srcW = webs[uf.Find(u.reachingDefs[0])];
      if (!srcW.hasRawBits && !(srcW.defFlags & (kU | kS))) continue;

      const uint32_t numDst = NumDestOperands(inst);
      for (uint32_t d = 0; d < numDst; ++d) {
        const auto& dst = inst.operands[d];
        const uint8_t mask = MaskForOperandWrite(dst);
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          const uint32_t did = defIdTable[DefSlotIdx(u.instIdx, d, c)];
          if (did == kInvalidId) continue;
          auto& dw = webs[uf.Find(did)];
          if (!dw.hasRawBits) {
            dw.hasRawBits = true;
            dw.defFlags |= (srcW.defFlags & (kU | kS)) ? (srcW.defFlags & (kU | kS)) : kU;
            propChanged = true;
          }
        }
      }
    }
  }

  std::vector<StorageBank> webBank(defs.size(), StorageBank::Float32);
  for (uint32_t d = 0; d < defs.size(); ++d) {
    if (uf.Find(d) != d) continue;
    const auto& w = webs[d];
    const uint8_t allFlags = w.defFlags | w.useFlags;

    if (w.allDefsCmp && w.hasAnyDef && w.hasAnyUse && !w.anyNonBoolUse &&
        !w.hasRawBits) {
      webBank[d] = StorageBank::Bool;
    } else if (w.allDefsCmp && w.hasAnyDef && w.anyNonBoolUse) {
      webBank[d] = StorageBank::Uint32;
    } else if (!w.hasRawBits && w.defFlags == kMF &&
               (w.useFlags == 0 || w.useFlags == kMF)) {
      webBank[d] = StorageBank::Min16Float;
    } else if (!w.hasRawBits && w.defFlags == kMI &&
               (w.useFlags == 0 || w.useFlags == kMI)) {
      webBank[d] = StorageBank::Min16Int;
    } else if (!w.hasRawBits && w.defFlags == kMU &&
               (w.useFlags == 0 || w.useFlags == kMU)) {
      webBank[d] = StorageBank::Min16Uint;
    } else if (w.hasRawBits || (allFlags & kU) != 0) {
      if ((allFlags & kS) != 0 && (allFlags & kU) == 0 && (allFlags & kF) == 0 &&
          !w.hasAnyUse) {
        webBank[d] = StorageBank::Sint32;
      } else if ((w.defFlags & kS) != 0 && (w.defFlags & (kU | kF)) == 0 &&
                 (w.useFlags & (kU | kF)) == 0) {
        webBank[d] = StorageBank::Sint32;
      } else {
        webBank[d] = StorageBank::Uint32;
      }
    } else if ((allFlags & kS) != 0 && (allFlags & kF) == 0) {
      webBank[d] = StorageBank::Sint32;
    } else {
      webBank[d] = StorageBank::Float32;
    }
  }

  for (uint32_t d = 0; d < defs.size(); ++d) {
    const StorageBank bank = webBank[uf.Find(d)];
    info.defBank[DefSlotIdx(defs[d].instIdx, defs[d].dstSlot, defs[d].lane)] = bank;
    if (defs[d].reg < tempCount && defs[d].isPrecise) {
      info.tempBankPrecise[defs[d].reg] |= static_cast<uint8_t>(1u << static_cast<uint8_t>(bank));
    }
  }
  for (const auto& u : uses) {
    StorageBank bank = StorageBank::Float32;
    if (!u.reachingDefs.empty()) {
      bank = webBank[uf.Find(u.reachingDefs[0])];
    }
    if (u.isRelIndex) {
      info.relUseBank[RelUseKey(u.instIdx, u.opIdx, u.relDim, u.lane)] = bank;
    } else {
      info.useBank[UseSlotIdx(u.instIdx, u.opIdx, u.lane)] = bank;
    }
  }

  std::vector<uint8_t> collapseClaimed;
  if (!info.hasSubroutines) {
    std::vector<StorageBank> defBanks(defs.size(), StorageBank::Float32);
    for (uint32_t d = 0; d < defs.size(); ++d) {
      defBanks[d] = webBank[uf.Find(d)];
    }
    RunCollapsePass(shader, phase, cfg, defIdTable, defs, uses, defBanks, mode,
                    info, collapseClaimed);

    // Promote Uint32 webs whose every non-skipped def is a Float32 collapse
    // sink (e.g. SelectZero / Step) and whose every live use is pure float.
    if (!info.collapsedOps.empty()) {
      std::vector<uint8_t> webHasDef(defs.size(), 0);
      std::vector<uint8_t> webAllFloatCollapse(defs.size(), 1);
      std::vector<uint8_t> webAllFloatUse(defs.size(), 1);
      for (uint32_t d = 0; d < defs.size(); ++d) {
        if (info.fusedDefSkip[defs[d].instIdx]) continue;
        const uint32_t root = uf.Find(d);
        if (webBank[root] != StorageBank::Uint32) continue;
        webHasDef[root] = 1;
        const auto cit = info.collapsedOps.find(defs[d].instIdx);
        if (cit == info.collapsedOps.end() ||
            cit->second.valueType != static_cast<uint8_t>(ValueType::Float32)) {
          webAllFloatCollapse[root] = 0;
        }
      }
      for (const auto& u : uses) {
        if (u.reachingDefs.empty()) continue;
        if (info.fusedDefSkip[u.instIdx] && u.instIdx < collapseClaimed.size() &&
            collapseClaimed[u.instIdx]) {
          continue;
        }
        const uint32_t root = uf.Find(u.reachingDefs[0]);
        if (!webHasDef[root]) continue;
        if (u.isRelIndex || u.wantsRawBits || u.flags != kF) {
          webAllFloatUse[root] = 0;
        }
      }
      bool promotedAny = false;
      for (uint32_t r = 0; r < defs.size(); ++r) {
        if (webHasDef[r] && webAllFloatCollapse[r] && webAllFloatUse[r]) {
          webBank[r] = StorageBank::Float32;
          promotedAny = true;
        }
      }
      if (promotedAny) {
        for (uint32_t d = 0; d < defs.size(); ++d) {
          const StorageBank bank = webBank[uf.Find(d)];
          info.defBank[DefSlotIdx(defs[d].instIdx, defs[d].dstSlot,
                                  defs[d].lane)] = bank;
        }
        for (const auto& u : uses) {
          if (u.isRelIndex || u.reachingDefs.empty()) continue;
          const StorageBank bank = webBank[uf.Find(u.reachingDefs[0])];
          info.useBank[UseSlotIdx(u.instIdx, u.opIdx, u.lane)] = bank;
        }
      }
    }

    std::vector<FusionDefInfo> fDefs;
    fDefs.reserve(defs.size());
    for (uint32_t d = 0; d < defs.size(); ++d) {
      fDefs.push_back({defs[d].instIdx, defs[d].blockIdx, defs[d].useCount,
                       defs[d].lane, defs[d].isCmp, webBank[uf.Find(d)]});
    }
    std::vector<FusionUseInfo> fUses;
    fUses.reserve(uses.size());
    for (const auto& u : uses) {
      if (collapseClaimed[u.instIdx]) continue;
      fUses.push_back({u.instIdx, u.blockIdx, u.reg,
                       u.reachingDefs.empty() ? 0u : u.reachingDefs[0],
                       static_cast<uint32_t>(u.reachingDefs.size()), u.opIdx,
                       u.lane, u.boolOnlyUse, u.isRelIndex});
    }
    // Suppress fusion of any def claimed by a collapse.
    for (auto& fd : fDefs) {
      if (collapseClaimed[fd.instIdx]) fd.useCount = 0;
    }
    RunFusionPass(shader, phase, fDefs, fUses, mode, info);
  }

  std::vector<uint64_t> collapseArgKeys;
  if (!info.collapsedOps.empty()) {
    collapseArgKeys.reserve(info.collapsedOps.size() * 3);
    for (const auto& kv : info.collapsedOps) {
      for (uint8_t a = 0; a < kv.second.argCount; ++a) {
        const auto& ref = kv.second.args[a];
        collapseArgKeys.push_back(
            (static_cast<uint64_t>(ref.instIdx) << 8) | ref.opIdx);
      }
    }
    std::sort(collapseArgKeys.begin(), collapseArgKeys.end());
  }

  for (uint32_t d = 0; d < defs.size(); ++d) {
    if (info.fusedDefSkip[defs[d].instIdx]) continue;
    const StorageBank bank = webBank[uf.Find(d)];
    if (defs[d].reg < tempCount) {
      info.tempBankUsed[defs[d].reg] |= static_cast<uint8_t>(1u << static_cast<uint8_t>(bank));
    }
  }
  for (const auto& u : uses) {
    if (!u.isRelIndex && info.GetFusedDefInst(u.instIdx, u.opIdx, u.lane) >= 0) continue;
    if (info.fusedDefSkip[u.instIdx] && u.instIdx < collapseClaimed.size() &&
        collapseClaimed[u.instIdx]) {
      const uint64_t argKey =
          (static_cast<uint64_t>(u.instIdx) << 8) | u.opIdx;
      if (!std::binary_search(collapseArgKeys.begin(), collapseArgKeys.end(),
                              argKey)) {
        continue;
      }
    }
    StorageBank bank = StorageBank::Float32;
    if (!u.reachingDefs.empty()) bank = webBank[uf.Find(u.reachingDefs[0])];
    if (u.reg < tempCount) {
      info.tempBankUsed[u.reg] |= static_cast<uint8_t>(1u << static_cast<uint8_t>(bank));
    }
  }

  return info;
}

}  // namespace

StorageBank PhaseTypeInfo::GetDefBank(uint32_t instIdx, uint32_t dstSlot,
                                      uint8_t lane) const {
  const size_t idx = DefSlotIdx(instIdx, dstSlot, lane);
  return idx < defBank.size() ? defBank[idx] : StorageBank::Float32;
}

StorageBank PhaseTypeInfo::GetUseBank(uint32_t instIdx, uint32_t opIdx,
                                      uint8_t lane) const {
  const size_t idx = UseSlotIdx(instIdx, opIdx, lane);
  return idx < useBank.size() ? useBank[idx] : StorageBank::Float32;
}

StorageBank PhaseTypeInfo::GetRelUseBank(uint32_t instIdx, uint32_t opIdx,
                                         uint32_t dim, uint8_t lane) const {
  auto it = relUseBank.find(RelUseKey(instIdx, opIdx, dim, lane));
  return it != relUseBank.end() ? it->second : StorageBank::Float32;
}

bool PhaseTypeInfo::IsDefSkipped(uint32_t instIdx) const {
  return instIdx < fusedDefSkip.size() && fusedDefSkip[instIdx] != 0;
}

bool PhaseTypeInfo::MadNeedsPrecise(uint32_t instIdx) const {
  return instIdx < madNeedsPrecise.size() && madNeedsPrecise[instIdx] != 0;
}

int32_t PhaseTypeInfo::GetFusedDefInst(uint32_t instIdx, uint32_t opIdx,
                                       uint8_t lane) const {
  if (instIdx >= instHasFusedUse.size() || instHasFusedUse[instIdx] == 0) {
    return -1;
  }
  auto it = fusedUseToDef.find(FuseKey(instIdx, opIdx, lane));
  return it != fusedUseToDef.end() ? static_cast<int32_t>(it->second) : -1;
}

bool PhaseTypeInfo::IsTempBankUsed(uint32_t reg, StorageBank bank) const {
  if (reg >= tempBankUsed.size()) return false;
  return (tempBankUsed[reg] & (1u << static_cast<uint8_t>(bank))) != 0;
}

bool PhaseTypeInfo::IsTempBankPrecise(uint32_t reg, StorageBank bank) const {
  if (reg >= tempBankPrecise.size()) return false;
  return (tempBankPrecise[reg] & (1u << static_cast<uint8_t>(bank))) != 0;
}

ShaderTypeAnalysis AnalyzeTypes(const dxbc::DecodedShader& shader,
                                const ShaderLayout& layout,
                                const SignatureLayout& sigs, Mode mode) {
  ShaderTypeAnalysis result;
  result.phases.reserve(shader.phases.size());
  for (const auto& phase : shader.phases) {
    result.phases.push_back(
        AnalyzePhase(shader, phase, layout, sigs, shader.tempCount, mode));
  }
  return result;
}

}  // namespace dxbc2hlsl::analysis
