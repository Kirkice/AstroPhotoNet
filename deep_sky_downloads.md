# AstroPhotoNet 深空摄影下载清单

共 **53 组**单帧亮场与同源后期成片：Moana Project 45 组、SR Astrophysics 8 组。对应机器可读清单：[deep_sky_pairs.csv](deep_sky_pairs.csv)。

## 下载前

- **先试 `044 M15`**：亮场包约 303 MB。全量亮场 ZIP 约 140 GB，不含独立校准包、成片和解压空间。
- 每组下载所列的全部亮场分卷；同一组的多个分卷不是多个样本。校准包可能由多组共用，可按链接去重下载。SR Astrophysics 的校准帧随亮场 ZIP 提供。
- 亮场需自行配准并叠加为线性 source；成片是后期参考。训练前检查两者是否用了同一批亮场，并对齐裁切、旋转、缩放与像素网格。部分参考做过窄带配色、去星或拼接，按备注单独处理。
- 上次建表时，102 个亮场 ZIP 和 53 个成片链接均返回 HTTP 200。未下载归档、检查归档内部或验证像素对齐。这次只整理链接。
- 这些不是 Seestar 专用数据；如用于训练，留出自有 Seestar 数据做独立验证。

## Moana Project — 45 组

亮场为单帧 FITS。[原始数据许可](https://erellaz.com/moana/open-datasets/)为 CC BY 4.0，注明归属 `Moana Project`；后期成片的授权范围需单独核对，尤其是第三方处理的作品。

### 001 Horse Head nebula

- **亮场**：Individual FITS，3 个 ZIP，约 3.79 GB：[`Horse_Head_Part1.zip`](<https://erellaz.com/wp-content/uploads/2024/01/Horse_Head_Part1.zip>)、[`Horse_Head_Part2.zip`](<https://erellaz.com/wp-content/uploads/2024/01/Horse_Head_Part2.zip>)、[`Horse_Head_Part3.zip`](<https://erellaz.com/wp-content/uploads/2024/01/Horse_Head_Part3.zip>)
- **后期成片**：[`Foraxx.jpg`](<https://erellaz.com/wp-content/uploads/2024/02/Foraxx.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/moana/horse-head-nebula/>)
- **校准包**：[`2023-10-01_Calibration.zip`](<https://erellaz.com/wp-content/uploads/2023/10/2023-10-01_Calibration.zip>)
- **配对备注**：Hα + SII (Foraxx)

### 002 M86 and Virgo Cluster

- **亮场**：Individual FITS，3 个 ZIP，约 2.92 GB：[`M86_part_1.zip`](<https://erellaz.com/wp-content/uploads/2024/01/M86_part_1.zip>)、[`M86_part_2.zip`](<https://erellaz.com/wp-content/uploads/2024/01/M86_part_2.zip>)、[`M86_part_3.zip`](<https://erellaz.com/wp-content/uploads/2024/01/M86_part_3.zip>)
- **后期成片**：[`M86_RGB_DBE_NoiseX_decon_histo_defaultremoved.jpg`](<https://erellaz.com/wp-content/uploads/2024/02/M86_RGB_DBE_NoiseX_decon_histo_defaultremoved.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/moana/open-datasets/m86-and-virgo-cluster/>)
- **校准包**：[`2023-10-01_Calibration.zip`](<https://erellaz.com/wp-content/uploads/2023/10/2023-10-01_Calibration.zip>)

### 003 IC 405

- **亮场**：Individual FITS，3 个 ZIP，约 3.18 GB：[`IC405_part1.zip`](<https://erellaz.com/wp-content/uploads/2023/12/IC405_part1.zip>)、[`IC405_part2.zip`](<https://erellaz.com/wp-content/uploads/2023/12/IC405_part2.zip>)、[`IC405_part3.zip`](<https://erellaz.com/wp-content/uploads/2023/12/IC405_part3.zip>)
- **后期成片**：[`FlamingStar.jpg`](<https://erellaz.com/wp-content/uploads/2023/12/FlamingStar.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/moana/open-datasets/ic-405/>)
- **校准包**：[`2023-10-01_Calibration.zip`](<https://erellaz.com/wp-content/uploads/2023/10/2023-10-01_Calibration.zip>)
- **配对备注**：Hα + SII

### 004 Sculptor Galaxy

- **亮场**：Individual FITS，3 个 ZIP，约 3.34 GB：[`NGC-253_part1.zip`](<https://erellaz.com/wp-content/uploads/2023/12/NGC-253_part1.zip>)、[`NGC-253_part2.zip`](<https://erellaz.com/wp-content/uploads/2023/12/NGC-253_part2.zip>)、[`NGC-253_part3.zip`](<https://erellaz.com/wp-content/uploads/2023/12/NGC-253_part3.zip>)
- **后期成片**：[`ScultorGalaxy.jpg`](<https://erellaz.com/wp-content/uploads/2023/12/ScultorGalaxy.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/sculptor-galaxy/>)
- **校准包**：[`2023-10-01_Calibration.zip`](<https://erellaz.com/wp-content/uploads/2023/10/2023-10-01_Calibration.zip>)

### 005 Pelican

- **亮场**：Individual FITS，2 个 ZIP，约 1.81 GB：[`Pelican_P0.zip`](<https://erellaz.com/wp-content/uploads/2023/12/Pelican_P0.zip>)、[`Pelican_P1.zip`](<https://erellaz.com/wp-content/uploads/2023/12/Pelican_P1.zip>)
- **后期成片**：[`Pelican_final_paint.jpg`](<https://erellaz.com/wp-content/uploads/2023/12/Pelican_final_paint.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/moana/open-datasets/pelican/>)
- **校准包**：[`2023-10-01_Calibration.zip`](<https://erellaz.com/wp-content/uploads/2023/10/2023-10-01_Calibration.zip>)
- **配对备注**：narrowband (Foraxx)

### 006 Tadpole

- **亮场**：Individual FITS，2 个 ZIP，约 1.79 GB：[`Tadpole_P0.zip`](<https://erellaz.com/wp-content/uploads/2023/12/Tadpole_P0.zip>)、[`Tadpole_P1.zip`](<https://erellaz.com/wp-content/uploads/2023/12/Tadpole_P1.zip>)
- **后期成片**：[`Tadpole_nebula-edited.jpg`](<https://erellaz.com/wp-content/uploads/2023/12/Tadpole_nebula-edited.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/moana/open-datasets/tadpole/>)
- **校准包**：[`2023-10-01_Calibration.zip`](<https://erellaz.com/wp-content/uploads/2023/10/2023-10-01_Calibration.zip>)
- **配对备注**：narrowband (Foraxx)

### 007 M2

- **亮场**：Individual FITS，1 个 ZIP，约 921 MB：[`M2.zip`](<https://erellaz.com/wp-content/uploads/2023/11/M2.zip>)
- **后期成片**：[`M2.jpg`](<https://erellaz.com/wp-content/uploads/2023/11/M2.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/moana/open-datasets/m2-2/>)
- **校准包**：[`2023-10-01_Calibration.zip`](<https://erellaz.com/wp-content/uploads/2023/10/2023-10-01_Calibration.zip>)

### 008 M45

- **亮场**：Individual FITS，4 个 ZIP，约 7.22 GB：[`M45_Part1.zip`](<https://erellaz.com/wp-content/uploads/2023/11/M45_Part1.zip>)、[`M45_Part2.zip`](<https://erellaz.com/wp-content/uploads/2023/11/M45_Part2.zip>)、[`M45_Part3.zip`](<https://erellaz.com/wp-content/uploads/2023/11/M45_Part3.zip>)、[`M45_Part4.zip`](<https://erellaz.com/wp-content/uploads/2023/11/M45_Part4.zip>)
- **后期成片**：[`M45_RGB_denoise_decon_solved_CC.jpg`](<https://erellaz.com/wp-content/uploads/2023/11/M45_RGB_denoise_decon_solved_CC.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/moana/open-datasets/m45/>)
- **校准包**：[`2023-10-01_Calibration.zip`](<https://erellaz.com/wp-content/uploads/2023/10/2023-10-01_Calibration.zip>)

### 009 IC 443 Jellyfish nebula

- **亮场**：Individual FITS，2 个 ZIP，约 3.27 GB：[`IC443_SHO_P1.zip`](<https://erellaz.com/wp-content/uploads/2023/10/IC443_SHO_P1.zip>)、[`IC443_SHO_P2.zip`](<https://erellaz.com/wp-content/uploads/2023/10/IC443_SHO_P2.zip>)
- **后期成片**：[`IC443_final-edited.jpg`](<https://erellaz.com/wp-content/uploads/2023/10/IC443_final-edited.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/moana/open-datasets/ic-443-jellyfish-nebula/>)
- **校准包**：[`2023-10-01_Calibration.zip`](<https://erellaz.com/wp-content/uploads/2023/10/2023-10-01_Calibration.zip>)
- **配对备注**：Hα + OIII; use the SHO-named packs

### 010 Baby Eagle

- **亮场**：Individual FITS，4 个 ZIP，约 5.84 GB：[`Baby-Eagle_P1.zip`](<https://erellaz.com/wp-content/uploads/2023/10/Baby-Eagle_P1.zip>)、[`Baby-Eagle_P2.zip`](<https://erellaz.com/wp-content/uploads/2023/10/Baby-Eagle_P2.zip>)、[`Baby-Eagle_P3.zip`](<https://erellaz.com/wp-content/uploads/2023/10/Baby-Eagle_P3.zip>)、[`Baby-Eagle_P4.zip`](<https://erellaz.com/wp-content/uploads/2023/10/Baby-Eagle_P4.zip>)
- **后期成片**：[`BabyEagle.jpg`](<https://erellaz.com/wp-content/uploads/2023/10/BabyEagle.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/moana/open-datasets/baby-eagle/>)
- **校准包**：[`2023-10-01_Calibration.zip`](<https://erellaz.com/wp-content/uploads/2023/10/2023-10-01_Calibration.zip>)

### 011 NGC 7000

- **亮场**：Individual FITS，2 个 ZIP，约 2.97 GB：[`NGC_7000_P1.zip`](<https://erellaz.com/wp-content/uploads/2023/10/NGC_7000_P1.zip>)、[`NGC_7000_P2.zip`](<https://erellaz.com/wp-content/uploads/2023/10/NGC_7000_P2.zip>)
- **后期成片**：[`NGC7000-edited.jpg`](<https://erellaz.com/wp-content/uploads/2023/10/NGC7000-edited.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/moana/open-datasets/ngc-7000/>)
- **校准包**：[`2023-10-01_Calibration.zip`](<https://erellaz.com/wp-content/uploads/2023/10/2023-10-01_Calibration.zip>)
- **配对备注**：SHO (Foraxx)

### 012 NGC 6946: the fireworks galaxy

- **亮场**：Individual FITS，1 个 ZIP，约 2.04 GB：[`NGC_6946.zip`](<https://erellaz.com/wp-content/uploads/2023/10/NGC_6946.zip>)
- **后期成片**：[`NGC6946.jpg`](<https://erellaz.com/wp-content/uploads/2023/10/NGC6946.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/moana/open-datasets/ngc-6946-the-fireworks-galaxy/>)
- **校准包**：[`2023-10-01_Calibration.zip`](<https://erellaz.com/wp-content/uploads/2023/10/2023-10-01_Calibration.zip>)
- **配对备注**：RGB; photo credited to George

### 013 NGC 6960 in Cygnus

- **亮场**：Individual FITS，2 个 ZIP，约 2.61 GB：[`NGC_6960_RGB_P1.zip`](<https://erellaz.com/wp-content/uploads/2023/10/NGC_6960_RGB_P1.zip>)、[`NGC_6960_RGB_P2.zip`](<https://erellaz.com/wp-content/uploads/2023/10/NGC_6960_RGB_P2.zip>)
- **后期成片**：[`NGC6960_RGB_semi_final.jpg`](<https://erellaz.com/wp-content/uploads/2023/10/NGC6960_RGB_semi_final.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/moana/ngc-6960-in-cygnus/>)
- **校准包**：[`2023-10-01_Calibration.zip`](<https://erellaz.com/wp-content/uploads/2023/10/2023-10-01_Calibration.zip>)、[`2023-09-25_Calibration.zip`](<https://erellaz.com/wp-content/uploads/2023/09/2023-09-25_Calibration.zip>)、[`Calibration_Masters_G90.zip`](<https://erellaz.com/wp-content/uploads/2022/12/Calibration_Masters_G90.zip>)
- **配对备注**：RGB; use RGB packs

### 014 NGC 6914

- **亮场**：Individual FITS，3 个 ZIP，约 4.59 GB：[`NGC_6914_P1.zip`](<https://erellaz.com/wp-content/uploads/2023/09/NGC_6914_P1.zip>)、[`NGC_6914_P2.zip`](<https://erellaz.com/wp-content/uploads/2023/09/NGC_6914_P2.zip>)、[`NGC_6914_P3.zip`](<https://erellaz.com/wp-content/uploads/2023/09/NGC_6914_P3.zip>)
- **后期成片**：[`NGC6914.jpg`](<https://erellaz.com/wp-content/uploads/2023/09/NGC6914.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/ngc-6914/>)
- **校准包**：[`2023-09-25_Calibration.zip`](<https://erellaz.com/wp-content/uploads/2023/09/2023-09-25_Calibration.zip>)、[`2023-10-01_Calibration.zip`](<https://erellaz.com/wp-content/uploads/2023/10/2023-10-01_Calibration.zip>)
- **配对备注**：RGB

### 015 Tulip Nebula

- **亮场**：Individual FITS，1 个 ZIP，约 884 MB：[`Tulip_RGB.zip`](<https://erellaz.com/wp-content/uploads/2023/08/Tulip_RGB.zip>)
- **后期成片**：[`Sh2-101-Tulip-Nebula-082523_solved.jpg`](<https://erellaz.com/wp-content/uploads/2023/08/Sh2-101-Tulip-Nebula-082523_solved.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/moana/open-datasets/tulip-nebula/>)
- **校准包**：[`Calibration_Masters_G90.zip`](<https://erellaz.com/wp-content/uploads/2022/12/Calibration_Masters_G90.zip>)
- **配对备注**：RGB; photo credited to George H.

### 016 Wizard Nebula

- **亮场**：Individual FITS，1 个 ZIP，约 802 MB：[`NGC-7380_RGB.zip`](<https://erellaz.com/wp-content/uploads/2023/08/NGC-7380_RGB.zip>)
- **后期成片**：[`Wizard-850x642.jpg`](<https://erellaz.com/wp-content/uploads/2023/08/Wizard-850x642.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/moana/open-datasets/wizard-nebula/>)
- **校准包**：[`Calibration_300s_Lum_gain90.zip`](<https://erellaz.com/wp-content/uploads/2023/04/Calibration_300s_Lum_gain90.zip>)
- **配对备注**：RGB; photo credited to George H.

### 017 Lagoon Nebula

- **亮场**：Individual FITS，8 个 ZIP，约 7.89 GB：[`M8_T1P1_RGB.zip`](<https://erellaz.com/wp-content/uploads/2023/07/M8_T1P1_RGB.zip>)、[`M8_T1P2_RGB.zip`](<https://erellaz.com/wp-content/uploads/2023/07/M8_T1P2_RGB.zip>)、[`M8_T2P1_RGB.zip`](<https://erellaz.com/wp-content/uploads/2023/07/M8_T2P1_RGB.zip>)、[`M8_T2P2_RGB.zip`](<https://erellaz.com/wp-content/uploads/2023/07/M8_T2P2_RGB.zip>)、[`M8_T1_SHO.zip`](<https://erellaz.com/wp-content/uploads/2023/08/M8_T1_SHO.zip>)、[`M8_T2_SHO.zip`](<https://erellaz.com/wp-content/uploads/2023/08/M8_T2_SHO.zip>)、[`M8_T1_300_RGB.zip`](<https://erellaz.com/wp-content/uploads/2023/07/M8_T1_300_RGB.zip>)、[`M8_T2_300_RGB.zip`](<https://erellaz.com/wp-content/uploads/2023/07/M8_T2_300_RGB.zip>)
- **后期成片**：[`M8_lagoon_final.jpg`](<https://erellaz.com/wp-content/uploads/2023/08/M8_lagoon_final.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/moana/open-datasets/lagoon-nebula/>)
- **校准包**：[`Calibration_Masters_G90.zip`](<https://erellaz.com/wp-content/uploads/2022/12/Calibration_Masters_G90.zip>)
- **配对备注**：two-panel mosaic; check source page for filter/exposure recipe

### 018 The Wing

- **亮场**：Individual FITS，3 个 ZIP，约 3.57 GB：[`Wing_RGB_part1.zip`](<https://erellaz.com/wp-content/uploads/2023/07/Wing_RGB_part1.zip>)、[`Wing_RGB_part2.zip`](<https://erellaz.com/wp-content/uploads/2023/07/Wing_RGB_part2.zip>)、[`Wing_SHO.zip`](<https://erellaz.com/wp-content/uploads/2023/07/Wing_SHO.zip>)
- **后期成片**：[`Foraxx_with_color_stars.jpg`](<https://erellaz.com/wp-content/uploads/2023/07/Foraxx_with_color_stars.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/moana/open-datasets/the-wing/>)
- **校准包**：[`Calibration_Masters_G90.zip`](<https://erellaz.com/wp-content/uploads/2022/12/Calibration_Masters_G90.zip>)
- **配对备注**：SHO + RGB stars; independent eastern panel adjacent to Bat Nebula

### 019 Trifid Nebula

- **亮场**：Individual FITS，4 个 ZIP，约 6.03 GB：[`M20_part1.zip`](<https://erellaz.com/wp-content/uploads/2023/07/M20_part1.zip>)、[`M20_part2.zip`](<https://erellaz.com/wp-content/uploads/2023/07/M20_part2.zip>)、[`M20_part3.zip`](<https://erellaz.com/wp-content/uploads/2023/07/M20_part3.zip>)、[`M20_L.zip`](<https://erellaz.com/wp-content/uploads/2023/07/M20_L.zip>)
- **后期成片**：[`M20_color_DBE_Decon_solved_histo_saturation.jpg`](<https://erellaz.com/wp-content/uploads/2023/07/M20_color_DBE_Decon_solved_histo_saturation.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/moana/open-datasets/trifid-nebula/>)
- **校准包**：[`Calibration_Masters_G90.zip`](<https://erellaz.com/wp-content/uploads/2022/12/Calibration_Masters_G90.zip>)
- **配对备注**：LRGB

### 020 M5

- **亮场**：Individual FITS，1 个 ZIP，约 1.27 GB：[`M5_RGB.zip`](<https://erellaz.com/wp-content/uploads/2023/07/M5_RGB.zip>)
- **后期成片**：[`M5_Color-DBE_denoise_decon_solved_final-edited.jpg`](<https://erellaz.com/wp-content/uploads/2023/07/M5_Color-DBE_denoise_decon_solved_final-edited.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/moana/open-datasets/cluster-galore/>)
- **校准包**：[`Calibration_Masters_G90.zip`](<https://erellaz.com/wp-content/uploads/2022/12/Calibration_Masters_G90.zip>)
- **配对备注**：Independent RGB capture per cluster.

### 021 M13

- **亮场**：Individual FITS，2 个 ZIP，约 3.02 GB：[`M13_part1.zip`](<https://erellaz.com/wp-content/uploads/2023/07/M13_part1.zip>)、[`M13_part2.zip`](<https://erellaz.com/wp-content/uploads/2023/07/M13_part2.zip>)
- **后期成片**：[`M13_denoise_DBE_final-edited.jpg`](<https://erellaz.com/wp-content/uploads/2023/07/M13_denoise_DBE_final-edited.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/moana/open-datasets/cluster-galore/>)
- **校准包**：[`Calibration_Masters_G90.zip`](<https://erellaz.com/wp-content/uploads/2022/12/Calibration_Masters_G90.zip>)
- **配对备注**：Independent RGB capture per cluster.

### 022 M92

- **亮场**：Individual FITS，1 个 ZIP，约 1.60 GB：[`M92_RGB.zip`](<https://erellaz.com/wp-content/uploads/2023/07/M92_RGB.zip>)
- **后期成片**：[`M92_RGB_denoise_DBE_decon_histo-edited.jpg`](<https://erellaz.com/wp-content/uploads/2023/07/M92_RGB_denoise_DBE_decon_histo-edited.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/moana/open-datasets/cluster-galore/>)
- **校准包**：[`Calibration_Masters_G90.zip`](<https://erellaz.com/wp-content/uploads/2022/12/Calibration_Masters_G90.zip>)
- **配对备注**：Independent RGB capture per cluster.

### 023 M27

- **亮场**：Individual FITS，2 个 ZIP，约 2.06 GB：[`M27_part1.zip`](<https://erellaz.com/wp-content/uploads/2023/06/M27_part1.zip>)、[`M27_part2.zip`](<https://erellaz.com/wp-content/uploads/2023/06/M27_part2.zip>)
- **后期成片**：[`M27_final.jpg`](<https://erellaz.com/wp-content/uploads/2023/06/M27_final.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/moana/open-datasets/m27/>)
- **校准包**：[`Calibration_300s_Lum_gain90.zip`](<https://erellaz.com/wp-content/uploads/2023/04/Calibration_300s_Lum_gain90.zip>)
- **配对备注**：SHO; omit RGB packs

### 024 Bat nebula

- **亮场**：Individual FITS，1 个 ZIP，约 1.44 GB：[`NGC6995.zip`](<https://erellaz.com/wp-content/uploads/2023/06/NGC6995.zip>)
- **后期成片**：[`Bat_final.jpg`](<https://erellaz.com/wp-content/uploads/2023/06/Bat_final.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/moana/open-datasets/bat-nebula/>)
- **校准包**：[`Calibration_Masters_G90.zip`](<https://erellaz.com/wp-content/uploads/2022/12/Calibration_Masters_G90.zip>)
- **配对备注**：SHO; independent panel adjacent to The Wing

### 025 M57 ring nebula

- **亮场**：Individual FITS，2 个 ZIP，约 2.17 GB：[`M57_part1.zip`](<https://erellaz.com/wp-content/uploads/2023/06/M57_part1.zip>)、[`M57_part2.zip`](<https://erellaz.com/wp-content/uploads/2023/06/M57_part2.zip>)
- **后期成片**：[`M57_SHO.jpg`](<https://erellaz.com/wp-content/uploads/2023/06/M57_SHO.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/m57-ring-nebula/>)
- **校准包**：[`Calibration_Masters_G90.zip`](<https://erellaz.com/wp-content/uploads/2022/12/Calibration_Masters_G90.zip>)
- **配对备注**：HSO; starless target

### 026 Needle galaxy

- **亮场**：Individual FITS，1 个 ZIP，约 1.69 GB：[`NGC-4565.zip`](<https://erellaz.com/wp-content/uploads/2023/05/NGC-4565.zip>)
- **后期成片**：[`NGC4565.png`](<https://erellaz.com/wp-content/uploads/2023/05/NGC4565.png>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/moana/open-datasets/needle-galaxy/>)
- **校准包**：[`Calibration_Masters_G90.zip`](<https://erellaz.com/wp-content/uploads/2022/12/Calibration_Masters_G90.zip>)

### 027 Pickering's triangle

- **亮场**：Individual FITS，1 个 ZIP，约 1.20 GB：[`NGC_6979_HSO.zip`](<https://erellaz.com/wp-content/uploads/2023/05/NGC_6979_HSO.zip>)
- **后期成片**：[`Combo2.jpg`](<https://erellaz.com/wp-content/uploads/2023/05/Combo2.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/pickerings-triangle/>)
- **校准包**：[`Calibration_Masters_G90.zip`](<https://erellaz.com/wp-content/uploads/2022/12/Calibration_Masters_G90.zip>)
- **配对备注**：narrowband

### 028 M104: the Sombrero Galaxy

- **亮场**：Individual FITS，3 个 ZIP，约 3.43 GB：[`M104_1.zip`](<https://erellaz.com/wp-content/uploads/2023/04/M104_1.zip>)、[`M104_2.zip`](<https://erellaz.com/wp-content/uploads/2023/04/M104_2.zip>)、[`M104_starfield.zip`](<https://erellaz.com/wp-content/uploads/2023/04/M104_starfield.zip>)
- **后期成片**：[`M104_P.jpg`](<https://erellaz.com/wp-content/uploads/2023/04/M104_P.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/moana/m104-the-sombrero-galaxy/>)
- **校准包**：[`Calibration_Masters_G90.zip`](<https://erellaz.com/wp-content/uploads/2022/12/Calibration_Masters_G90.zip>)
- **配对备注**：RGB; the star-field pack is separate

### 029 Messier 97

- **亮场**：Individual FITS，1 个 ZIP，约 1.35 GB：[`M97.zip`](<https://erellaz.com/wp-content/uploads/2023/04/M97.zip>)
- **后期成片**：[`M97_RGB-850x642.jpg`](<https://erellaz.com/wp-content/uploads/2023/04/M97_RGB-850x642.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/moana/messier-97/>)
- **校准包**：[`Calibration_Masters_G90.zip`](<https://erellaz.com/wp-content/uploads/2022/12/Calibration_Masters_G90.zip>)
- **配对备注**：RGB shown; archive also has narrowband

### 030 M 94

- **亮场**：Individual FITS，3 个 ZIP，约 2.61 GB：[`M94_part1.zip`](<https://erellaz.com/wp-content/uploads/2023/04/M94_part1.zip>)、[`M94_part2.zip`](<https://erellaz.com/wp-content/uploads/2023/04/M94_part2.zip>)、[`M94Starfield.zip`](<https://erellaz.com/wp-content/uploads/2023/04/M94Starfield.zip>)
- **后期成片**：[`M94_F_crop.jpg`](<https://erellaz.com/wp-content/uploads/2023/04/M94_F_crop.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/m-94/>)
- **校准包**：[`Calibration_Masters_G90.zip`](<https://erellaz.com/wp-content/uploads/2022/12/Calibration_Masters_G90.zip>)

### 031 Messier 105's group

- **亮场**：Individual FITS，3 个 ZIP，约 3.57 GB：[`M105_1.zip`](<https://erellaz.com/wp-content/uploads/2023/04/M105_1.zip>)、[`M105_2.zip`](<https://erellaz.com/wp-content/uploads/2023/04/M105_2.zip>)、[`M105_starfield.zip`](<https://erellaz.com/wp-content/uploads/2023/04/M105_starfield.zip>)
- **后期成片**：[`M105_f-850x638.jpg`](<https://erellaz.com/wp-content/uploads/2023/04/M105_f-850x638.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/moana/open-datasets/messier-105s-group/>)
- **校准包**：[`Calibration_Masters_G90.zip`](<https://erellaz.com/wp-content/uploads/2022/12/Calibration_Masters_G90.zip>)

### 032 M51, the Whirlpool Galaxy

- **亮场**：Individual FITS，2 个 ZIP，约 3.21 GB：[`M51.zip`](<https://erellaz.com/wp-content/uploads/2023/01/M51.zip>)、[`M51_starfield.zip`](<https://erellaz.com/wp-content/uploads/2023/03/M51_starfield.zip>)
- **后期成片**：[`M51.jpg`](<https://erellaz.com/wp-content/uploads/2023/01/M51.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/moana/open-datasets/m51-the-whirlpool-galaxy/>)
- **校准包**：[`Calibration_Masters_G90.zip`](<https://erellaz.com/wp-content/uploads/2022/12/Calibration_Masters_G90.zip>)

### 033 Rosette nebula

- **亮场**：Individual FITS，2 个 ZIP，约 3.85 GB：[`Rosette_part1.zip`](<https://erellaz.com/wp-content/uploads/2023/01/Rosette_part1.zip>)、[`Rosette_part2.zip`](<https://erellaz.com/wp-content/uploads/2023/01/Rosette_part2.zip>)
- **后期成片**：[`RGB_Rosette-850x643.jpg`](<https://erellaz.com/wp-content/uploads/2023/01/RGB_Rosette-850x643.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/moana/open-datasets/rosette-nebula/>)
- **校准包**：[`Calibration_Masters_G90.zip`](<https://erellaz.com/wp-content/uploads/2022/12/Calibration_Masters_G90.zip>)
- **配对备注**：RGB shown; archives contain RGB and SHO

### 034 M1 the crab nebula

- **亮场**：Individual FITS，2 个 ZIP，约 2.53 GB：[`M1-part1.zip`](<https://erellaz.com/wp-content/uploads/2023/01/M1-part1.zip>)、[`M1-part2.zip`](<https://erellaz.com/wp-content/uploads/2023/01/M1-part2.zip>)
- **后期成片**：[`M1_RGB-850x799.jpg`](<https://erellaz.com/wp-content/uploads/2023/01/M1_RGB-850x799.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/moana/m1-the-crab-nebula/>)
- **校准包**：[`Calibration_Masters_G90.zip`](<https://erellaz.com/wp-content/uploads/2022/12/Calibration_Masters_G90.zip>)
- **配对备注**：RGB shown; archives contain RGB and SHO

### 035 M77 Galaxy

- **亮场**：Individual FITS，1 个 ZIP，约 1.21 GB：[`M77-RAWs.zip`](<https://erellaz.com/wp-content/uploads/2023/01/M77-RAWs.zip>)
- **后期成片**：[`M77-850x667.jpg`](<https://erellaz.com/wp-content/uploads/2023/01/M77-850x667.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/moana/m77-galaxy/>)
- **校准包**：[`Calibration_Masters_G90.zip`](<https://erellaz.com/wp-content/uploads/2022/12/Calibration_Masters_G90.zip>)

### 036 M33 mosaic

- **亮场**：Individual FITS，4 个 ZIP，约 4.72 GB：[`M33-tile1_part1.zip`](<https://erellaz.com/wp-content/uploads/2023/01/M33-tile1_part1.zip>)、[`M33-tile1_part2.zip`](<https://erellaz.com/wp-content/uploads/2023/01/M33-tile1_part2.zip>)、[`M33-tile2_part3.zip`](<https://erellaz.com/wp-content/uploads/2023/01/M33-tile2_part3.zip>)、[`M33-tile2_part4.zip`](<https://erellaz.com/wp-content/uploads/2023/01/M33-tile2_part4.zip>)
- **后期成片**：[`M33-850x564.jpg`](<https://erellaz.com/wp-content/uploads/2023/01/M33-850x564.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/moana/open-datasets/m33-mosaic/>)
- **校准包**：[`Calibration_Masters_G90.zip`](<https://erellaz.com/wp-content/uploads/2022/12/Calibration_Masters_G90.zip>)
- **配对备注**：RGB + Hα mosaic, two tiles

### 037 Running Man

- **亮场**：Individual FITS，1 个 ZIP，约 1.67 GB：[`Running_Man_Orion.zip`](<https://erellaz.com/wp-content/uploads/2023/01/Running_Man_Orion.zip>)
- **后期成片**：[`Running_Man-850x643.jpg`](<https://erellaz.com/wp-content/uploads/2023/01/Running_Man-850x643.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/moana/open-datasets/running-man/>)
- **校准包**：[`Calibration_Masters_G90.zip`](<https://erellaz.com/wp-content/uploads/2022/12/Calibration_Masters_G90.zip>)

### 038 Shadow of California

- **亮场**：Individual FITS，1 个 ZIP，约 1.14 GB：[`ngc1499_California.zip`](<https://erellaz.com/wp-content/uploads/2022/12/ngc1499_California.zip>)
- **后期成片**：[`California.jpg`](<https://erellaz.com/wp-content/uploads/2022/12/California.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/moana/open-datasets/shadow-of-california/>)
- **校准包**：[`Calibration_Masters_G90.zip`](<https://erellaz.com/wp-content/uploads/2022/12/Calibration_Masters_G90.zip>)
- **配对备注**：Hα + SII

### 039 Thor's helmet

- **亮场**：Individual FITS，1 个 ZIP，约 2.11 GB：[`ngc2359_Thor_Helmet.zip`](<https://erellaz.com/wp-content/uploads/2022/12/ngc2359_Thor_Helmet.zip>)
- **后期成片**：[`ThorHelmet_Ha_OIII_only.jpg`](<https://erellaz.com/wp-content/uploads/2022/12/ThorHelmet_Ha_OIII_only.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/moana/open-datasets/thors-helmet/>)
- **校准包**：[`Calibration_Masters_G90.zip`](<https://erellaz.com/wp-content/uploads/2022/12/Calibration_Masters_G90.zip>)
- **配对备注**：Hα + OIII; archive also has other filters

### 040 M16

- **亮场**：Individual FITS，1 个 ZIP，约 840 MB：[`M16_eagle_60sec_1x1_RGB.zip`](<https://erellaz.com/wp-content/uploads/2022/11/M16_eagle_60sec_1x1_RGB.zip>)
- **后期成片**：[`M16_color.jpg`](<https://erellaz.com/wp-content/uploads/2022/11/M16_color.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/m16/>)
- **校准包**：[`Calibration_Masters_G90.zip`](<https://erellaz.com/wp-content/uploads/2022/12/Calibration_Masters_G90.zip>)
- **配对备注**：RGB; use RGB pack

### 041 Helix

- **亮场**：Individual FITS，1 个 ZIP，约 1.20 GB：[`ngc7293_helix_60sec_1x1_RGB.zip`](<https://erellaz.com/wp-content/uploads/2022/11/ngc7293_helix_60sec_1x1_RGB.zip>)
- **后期成片**：[`helix_RGB.jpg`](<https://erellaz.com/wp-content/uploads/2022/11/helix_RGB.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/helix/>)
- **校准包**：[`Calibration_Masters_G90.zip`](<https://erellaz.com/wp-content/uploads/2022/12/Calibration_Masters_G90.zip>)
- **配对备注**：RGB; use RGB pack

### 042 Crescent Nebula

- **亮场**：Individual FITS，2 个 ZIP，约 2.09 GB：[`ngc6888_crescent_60sec_1x1_RGB1.zip`](<https://erellaz.com/wp-content/uploads/2022/11/ngc6888_crescent_60sec_1x1_RGB1.zip>)、[`ngc6888_crescent_60sec_1x1_RGB2.zip`](<https://erellaz.com/wp-content/uploads/2022/11/ngc6888_crescent_60sec_1x1_RGB2.zip>)
- **后期成片**：[`crescent_rgb2.jpg`](<https://erellaz.com/wp-content/uploads/2022/11/crescent_rgb2.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/crescent-nebula/>)
- **校准包**：[`Calibration_Masters_G90.zip`](<https://erellaz.com/wp-content/uploads/2022/12/Calibration_Masters_G90.zip>)
- **配对备注**：RGB; use RGB packs

### 043 Cocoon

- **亮场**：Individual FITS，1 个 ZIP，约 1.21 GB：[`ic5146_cocoon_cygnus_60sec_1x1_RGB.zip`](<https://erellaz.com/wp-content/uploads/2022/11/ic5146_cocoon_cygnus_60sec_1x1_RGB.zip>)
- **后期成片**：[`cocoon_rgb4.jpg`](<https://erellaz.com/wp-content/uploads/2022/11/cocoon_rgb4.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/moana/open-datasets/cocoon/>)
- **校准包**：[`Calibration_Masters_G90.zip`](<https://erellaz.com/wp-content/uploads/2022/12/Calibration_Masters_G90.zip>)
- **配对备注**：RGB; use RGB pack

### 044 M15

- **亮场**：Individual FITS，1 个 ZIP，约 303 MB：[`M15_60sec_1x1_RGB.zip`](<https://erellaz.com/wp-content/uploads/2022/11/M15_60sec_1x1_RGB.zip>)
- **后期成片**：[`M15.jpg`](<https://erellaz.com/wp-content/uploads/2022/11/M15.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/moana/open-datasets/m15/>)
- **校准包**：[`Calibration_Masters_G90.zip`](<https://erellaz.com/wp-content/uploads/2022/12/Calibration_Masters_G90.zip>)

### 045 M74: a face on spiral galaxy

- **亮场**：Individual FITS，1 个 ZIP，约 1.78 GB：[`m74.zip`](<https://erellaz.com/wp-content/uploads/2022/12/m74.zip>)
- **后期成片**：[`M74.jpg`](<https://erellaz.com/wp-content/uploads/2022/12/M74.jpg>)
- **来源**：[拍摄与处理说明](<https://erellaz.com/moana/open-datasets/m74-a-face-on-spiral-galaxy/>)
- **校准包**：[`Calibration_Masters_G90.zip`](<https://erellaz.com/wp-content/uploads/2022/12/Calibration_Masters_G90.zip>)
- **配对备注**：RGB with enhanced Hα

## SR Astrophysics — 8 组

亮场为 Canon CR2。按[原始目录](https://amor.cms.hu-berlin.de/~rodrigus/datasets.html)说明，每个 ZIP 含亮场、暗场、平场、偏置帧及处理后的 FITS；下方成片链接是作者预览。[版权条款](https://amor.cms.hu-berlin.de/~rodrigus/copyright.html)允许个人使用，公开使用（含非商业）须取得书面许可。

### 046 Orion Nebula

- **亮场**：Individual Canon CR2，1 个 ZIP，约 2.40 GB：[`OrionNebula.zip`](<https://amor.cms.hu-berlin.de/~rodrigus/Resources/OrionNebula.zip>)
- **后期成片**：[`OrionPreview.png`](<https://amor.cms.hu-berlin.de/~rodrigus/Resources/OrionPreview.png>)
- **来源**：[拍摄与处理说明](<https://amor.cms.hu-berlin.de/~rodrigus/datasets.html>)

### 047 Whirlpool Galaxy

- **亮场**：Individual Canon CR2，1 个 ZIP，约 4.42 GB：[`WhirlpoolGalaxy.zip`](<https://amor.cms.hu-berlin.de/~rodrigus/Resources/WhirlpoolGalaxy.zip>)
- **后期成片**：[`WhirlpoolGalaxyFinal.jpg`](<https://amor.cms.hu-berlin.de/~rodrigus/Resources/WhirlpoolGalaxyFinal.jpg>)
- **来源**：[拍摄与处理说明](<https://amor.cms.hu-berlin.de/~rodrigus/datasets.html>)

### 048 Leo Triplett

- **亮场**：Individual Canon CR2，1 个 ZIP，约 3.38 GB：[`LeoTriplett.zip`](<https://amor.cms.hu-berlin.de/~rodrigus/Resources/LeoTriplett.zip>)
- **后期成片**：[`LeoTriplettPreview.jpg`](<https://amor.cms.hu-berlin.de/~rodrigus/Resources/LeoTriplettPreview.jpg>)
- **来源**：[拍摄与处理说明](<https://amor.cms.hu-berlin.de/~rodrigus/datasets.html>)

### 049 Pleiades

- **亮场**：Individual Canon CR2，1 个 ZIP，约 2.18 GB：[`Pleiades.zip`](<https://amor.cms.hu-berlin.de/~rodrigus/Resources/Pleiades.zip>)
- **后期成片**：[`PleiadesPreview.jpg`](<https://amor.cms.hu-berlin.de/~rodrigus/Resources/PleiadesPreview.jpg>)
- **来源**：[拍摄与处理说明](<https://amor.cms.hu-berlin.de/~rodrigus/datasets.html>)

### 050 Rosette Nebula

- **亮场**：Individual Canon CR2，1 个 ZIP，约 2.78 GB：[`Rosette.zip`](<https://amor.cms.hu-berlin.de/~rodrigus/Resources/Rosette.zip>)
- **后期成片**：[`RosettePreview.jpg`](<https://amor.cms.hu-berlin.de/~rodrigus/Resources/RosettePreview.jpg>)
- **来源**：[拍摄与处理说明](<https://amor.cms.hu-berlin.de/~rodrigus/datasets.html>)

### 051 Horsehead Nebula

- **亮场**：Individual Canon CR2，1 个 ZIP，约 1.38 GB：[`HorseheadNebula.zip`](<https://amor.cms.hu-berlin.de/~rodrigus/Resources/HorseheadNebula.zip>)
- **后期成片**：[`HorseheadPreview.jpg`](<https://amor.cms.hu-berlin.de/~rodrigus/Resources/HorseheadPreview.jpg>)
- **来源**：[拍摄与处理说明](<https://amor.cms.hu-berlin.de/~rodrigus/datasets.html>)

### 052 Jellyfish Nebula

- **亮场**：Individual Canon CR2，1 个 ZIP，约 3.75 GB：[`JellyfishNebula.zip`](<https://amor.cms.hu-berlin.de/~rodrigus/Resources/JellyfishNebula.zip>)
- **后期成片**：[`JellyfishNebulaPreview.jpg`](<https://amor.cms.hu-berlin.de/~rodrigus/Resources/JellyfishNebulaPreview.jpg>)
- **来源**：[拍摄与处理说明](<https://amor.cms.hu-berlin.de/~rodrigus/datasets.html>)

### 053 Heart Nebula

- **亮场**：Individual Canon CR2，1 个 ZIP，约 1.09 GB：[`HeartNebula.zip`](<https://amor.cms.hu-berlin.de/~rodrigus/Resources/HeartNebula.zip>)
- **后期成片**：[`HeartNebulaPreview.jpg`](<https://amor.cms.hu-berlin.de/~rodrigus/Resources/HeartNebulaPreview.jpg>)
- **来源**：[拍摄与处理说明](<https://amor.cms.hu-berlin.de/~rodrigus/datasets.html>)
