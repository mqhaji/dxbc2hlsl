cs_5_0
dcl_globalFlags refactoringAllowed | enableDoublePrecisionFloatOps
dcl_constantbuffer CB0[5], immediateIndexed
dcl_uav_structured u0, 16
dcl_input vThreadID.x
dcl_temps 9
dcl_thread_group 1, 1, 1
mov r0.xyzw, cb0[0].xyzw
mov r1.xyzw, cb0[1].xyzw
nop
if_nz l(0)
  abort
endif
// uaddc (4-lane + overflowing 2-lane with matching .xy masks and aliased src/dst)
uaddc r2.xyzw, r3.xyzw, r0.xyzw, r1.xyzw
uaddc r4.xy, r8.xy, r0.xyxx, l(0xffffffff, 1, 0, 0)
// usubb (4-lane + borrowing 2-lane with matching .zw masks)
usubb r5.xyzw, r6.xyzw, r0.xyzw, r1.xyzw
usubb r7.zw, r8.zw, l(0, 0, 0, 5), r1.zzww
// umul (full hi+lo and lo-only with null hi)
umul r0.xy, r1.xy, r2.xyxx, r5.xyxx
umul null, r0.zw, r2.zzwz, r5.zzwz
// umad (4-lane)
umad r2.xyzw, r2.xyzw, r3.xyzw, r6.xyzw
// dmov (2-lane .xy and .zw + dadd)
dmov r3.xy, cb0[3].xyxy
dmov r3.zw, cb0[4].xyxy
dadd r3.xyzw, r3.xyzw, r3.zwxy
// continuec_nz and continuec_z inside a loop
mov r6.x, l(0)
mov r6.y, l(0)
loop
  uge r6.z, r6.x, l(6)
  breakc_nz r6.z
  iadd r6.x, r6.x, l(1)
  and r6.w, r6.x, l(1)
  continuec_nz r6.w
  ieq r6.w, r6.x, l(4)
  continuec_z r6.w
  iadd r6.y, r6.y, r6.x
endloop
// callc_nz and callc_z
and r6.z, cb0[2].x, l(1)
callc_nz r6.z, label0
callc_z r6.z, label1
// combine results into r5.xyzw and store u0[0]
iadd r5.x, r0.x, r0.z
iadd r5.y, r1.x, r8.x
iadd r5.z, r8.z, r2.x
iadd r5.w, r6.y, r3.x
xor r5.w, r5.w, r3.w
xor r5.z, r5.z, vThreadID.x
ishl r7.x, vThreadID.x, l(1)
store_structured u0.xyzw, r7.x, l(0), r5.xyzw
// retc_nz early return in main (after observable write to u0[tid*2])
and r6.w, cb0[2].y, l(1)
retc_nz r6.w
iadd r5.x, r5.x, r4.x
iadd r5.y, r5.y, r7.z
iadd r5.z, r2.y, r2.z
iadd r5.w, r2.w, r6.x
iadd r7.y, r7.x, l(1)
store_structured u0.xyzw, r7.y, l(0), r5.xyzw
ret
label label0
iadd r2.x, r2.x, l(17)
retc_z cb0[2].z
iadd r2.y, r2.y, l(31)
ret
label label1
iadd r2.x, r2.x, l(23)
retc_nz cb0[2].w
iadd r2.z, r2.z, l(41)
ret
