# CREDITS

Media assets used by this university demo dashboard (earthquake inspection robots). **The media files themselves are
not in this repository;** this list is kept as the record of their sources and licences.

Generated 2026-10-03. All items were retrieved through the Wikimedia Commons API (`https://commons.wikimedia.org/w/api.php`) except the crack dataset, which comes from the DeepCrack GitHub repository.

## Licence summary

| Source | Licences used |
| --- | --- |
| `cracks/` | DeepCrack research dataset (academic use, citation required) |
| `defects/` | CC BY, CC BY-SA, CC0, Public domain |
| `video/` | CC BY, CC BY-SA, Public domain |

No non-commercial ("NC"), no-derivatives ("ND") or "fair use" items are included. Author and licence strings were taken from the Commons `extmetadata` API field and had HTML tags stripped.

## 1. Concrete crack photos with ground-truth masks

**Dataset:** DeepCrack dataset (Wuhan University Computer Vision and Remote Sensing Lab) - https://github.com/yhlleo/DeepCrack (dataset/DeepCrack.zip)

**Licence / terms:** Research dataset, free for academic use - cite Liu et al., "DeepCrack: A Deep Hierarchical Feature Learning Architecture for Crack Segmentation", Neurocomputing 338 (2019) 139-153, doi:10.1016/j.neucom.2019.01.036

All 40 images in `cracks/` are training-split pairs taken unmodified from that single dataset archive (they were already 544 x 384 px, i.e. under the 640 px limit, so no resizing was required for the photographs; masks were re-saved as binary PNG with the crack in white on black).

| # | Image | Mask |
| --- | --- | --- |
| 01 | `cracks/crack_001.jpg` | `cracks/crack_001_mask.png` |
| 02 | `cracks/crack_002.jpg` | `cracks/crack_002_mask.png` |
| 03 | `cracks/crack_003.jpg` | `cracks/crack_003_mask.png` |
| 04 | `cracks/crack_004.jpg` | `cracks/crack_004_mask.png` |
| 05 | `cracks/crack_005.jpg` | `cracks/crack_005_mask.png` |
| 06 | `cracks/crack_006.jpg` | `cracks/crack_006_mask.png` |
| 07 | `cracks/crack_007.jpg` | `cracks/crack_007_mask.png` |
| 08 | `cracks/crack_008.jpg` | `cracks/crack_008_mask.png` |
| 09 | `cracks/crack_009.jpg` | `cracks/crack_009_mask.png` |
| 10 | `cracks/crack_010.jpg` | `cracks/crack_010_mask.png` |
| 11 | `cracks/crack_011.jpg` | `cracks/crack_011_mask.png` |
| 12 | `cracks/crack_012.jpg` | `cracks/crack_012_mask.png` |
| 13 | `cracks/crack_013.jpg` | `cracks/crack_013_mask.png` |
| 14 | `cracks/crack_014.jpg` | `cracks/crack_014_mask.png` |
| 15 | `cracks/crack_015.jpg` | `cracks/crack_015_mask.png` |
| 16 | `cracks/crack_016.jpg` | `cracks/crack_016_mask.png` |
| 17 | `cracks/crack_017.jpg` | `cracks/crack_017_mask.png` |
| 18 | `cracks/crack_018.jpg` | `cracks/crack_018_mask.png` |
| 19 | `cracks/crack_019.jpg` | `cracks/crack_019_mask.png` |
| 20 | `cracks/crack_020.jpg` | `cracks/crack_020_mask.png` |
| 21 | `cracks/crack_021.jpg` | `cracks/crack_021_mask.png` |
| 22 | `cracks/crack_022.jpg` | `cracks/crack_022_mask.png` |
| 23 | `cracks/crack_023.jpg` | `cracks/crack_023_mask.png` |
| 24 | `cracks/crack_024.jpg` | `cracks/crack_024_mask.png` |
| 25 | `cracks/crack_025.jpg` | `cracks/crack_025_mask.png` |
| 26 | `cracks/crack_026.jpg` | `cracks/crack_026_mask.png` |
| 27 | `cracks/crack_027.jpg` | `cracks/crack_027_mask.png` |
| 28 | `cracks/crack_028.jpg` | `cracks/crack_028_mask.png` |
| 29 | `cracks/crack_029.jpg` | `cracks/crack_029_mask.png` |
| 30 | `cracks/crack_030.jpg` | `cracks/crack_030_mask.png` |
| 31 | `cracks/crack_031.jpg` | `cracks/crack_031_mask.png` |
| 32 | `cracks/crack_032.jpg` | `cracks/crack_032_mask.png` |
| 33 | `cracks/crack_033.jpg` | `cracks/crack_033_mask.png` |
| 34 | `cracks/crack_034.jpg` | `cracks/crack_034_mask.png` |
| 35 | `cracks/crack_035.jpg` | `cracks/crack_035_mask.png` |
| 36 | `cracks/crack_036.jpg` | `cracks/crack_036_mask.png` |
| 37 | `cracks/crack_037.jpg` | `cracks/crack_037_mask.png` |
| 38 | `cracks/crack_038.jpg` | `cracks/crack_038_mask.png` |
| 39 | `cracks/crack_039.jpg` | `cracks/crack_039_mask.png` |
| 40 | `cracks/crack_040.jpg` | `cracks/crack_040_mask.png` |

Total crack payload: 2.7 MB (40 photos + 40 masks).

## 2. Structural defect photographs (Wikimedia Commons)

All photographs were downloaded as 1024 px thumbnails (`iiurlwidth`) and re-encoded locally with Pillow to a longest side of 1024 px at JPEG quality 85. HTML tags were stripped from the author and licence fields.

### Spalling / concrete cover loss — `spalling/` (8 images)

| File | Title | Author | Licence | Source |
| --- | --- | --- | --- | --- |
| `defects/spalling/01_spalling_concrete_on_the_pier_columns_jpg.jpg` | Spalling concrete on the pier columns.jpg | OregonDOT | CC BY 2.0 | [Commons page](https://commons.wikimedia.org/wiki/File:Spalling_concrete_on_the_pier_columns.jpg) |
| `defects/spalling/02_concrete_spalling_caused_by_oxide_jacking_at_t.jpg` | Concrete spalling caused by oxide jacking at the Herbst Pavilion, Fort Mason Center, San Francisco.jpg | Cullen328 (Jim Heaphy) | CC BY-SA 3.0 | [Commons page](https://commons.wikimedia.org/wiki/File:Concrete_spalling_caused_by_oxide_jacking_at_the_Herbst_Pavilion,_Fort_Mason_Center,_San_Francisco.jpg) |
| `defects/spalling/03_concrete_spall_interior_of_unit_jpg.jpg` | Concrete spall (interior of unit).jpg | Ckwongb | CC BY-SA 4.0 | [Commons page](https://commons.wikimedia.org/wiki/File:Concrete_spall_(interior_of_unit).jpg) |
| `defects/spalling/04_lewis_river_bridge_spalling_concrete_422236300.jpg` | Lewis River Bridge - Spalling concrete (42223630094).jpg | Yellowstone National Park | Public domain | [Commons page](https://commons.wikimedia.org/wiki/File:Lewis_River_Bridge_-_Spalling_concrete_(42223630094).jpg) |
| `defects/spalling/05_northeast_entrance_road_bridge_with_spalling_c.jpg` | Northeast Entrance Road bridge with spalling concrete (52910290724).jpg | YellowstoneNPS | Public domain | [Commons page](https://commons.wikimedia.org/wiki/File:Northeast_Entrance_Road_bridge_with_spalling_concrete_(52910290724).jpg) |
| `defects/spalling/06_spalling_concrete_below_a167_m_sandyford_road_.jpg` | Spalling concrete below A167(M), Sandyford Road - geograph.org.uk - 8090941.jpg | Chris Morgan | CC BY-SA 2.0 | [Commons page](https://commons.wikimedia.org/wiki/File:Spalling_concrete_below_A167(M),_Sandyford_Road_-_geograph.org.uk_-_8090941.jpg) |
| `defects/spalling/07_concrete_deterioration_at_northwest_stair_at_d.jpg` | Concrete Deterioration at Northwest Stair at Dorchester Heights (d8956e3d-c980-4c69-beed-5cd788ae1dab).JPG | NPS Photo | Public domain | [Commons page](https://commons.wikimedia.org/wiki/File:Concrete_Deterioration_at_Northwest_Stair_at_Dorchester_Heights_(d8956e3d-c980-4c69-beed-5cd788ae1dab).JPG) |
| `defects/spalling/08_view_under_crown_point_viaduct_note_spalling_c.jpg` | VIEW UNDER CROWN POINT VIADUCT. NOTE SPALLING COLUMN IN FOREGROUND. - Historic Columbia River Highway, Crown Point Viaduct, Encircling Vista House at Crown Point, Troutdale, HAER ORE,26-TROUT.V,1C-6.t | https://www.loc.gov/pictures/item/or0364.photos.354574p | Public domain | [Commons page](https://commons.wikimedia.org/wiki/File:VIEW_UNDER_CROWN_POINT_VIADUCT._NOTE_SPALLING_COLUMN_IN_FOREGROUND._-_Historic_Columbia_River_Highway,_Crown_Point_Viaduct,_Encircling_Vista_House_at_Crown_Point,_Troutdale,_HAER_ORE,26-TROUT.V,1C-6.tif) |

### Exposed and corroded reinforcement — `exposed_rebar/` (8 images)

| File | Title | Author | Licence | Source |
| --- | --- | --- | --- | --- |
| `defects/exposed_rebar/01_broken_concrete_parking_chock_with_exposed_reb.jpg` | Broken concrete parking chock with exposed rebar.jpg | Grendelkhan | CC BY-SA 3.0 | [Commons page](https://commons.wikimedia.org/wiki/File:Broken_concrete_parking_chock_with_exposed_rebar.jpg) |
| `defects/exposed_rebar/02_cracked_concrete_and_rebar_jpg.jpg` | Cracked concrete and rebar.jpg | Downtowngal | CC BY-SA 4.0 | [Commons page](https://commons.wikimedia.org/wiki/File:Cracked_concrete_and_rebar.jpg) |
| `defects/exposed_rebar/03_reinforced_concrete_rusted_rebars_german_bunke.jpg` | Reinforced concrete rusted rebars german bunkers Pointe du Hoc.jpg | Jebulon | CC0 | [Commons page](https://commons.wikimedia.org/wiki/File:Reinforced_concrete_rusted_rebars_german_bunkers_Pointe_du_Hoc.jpg) |
| `defects/exposed_rebar/04_exposed_rebar_jpg.jpg` | Exposed rebar.jpg | OregonDOT | CC BY 2.0 | [Commons page](https://commons.wikimedia.org/wiki/File:Exposed_rebar.jpg) |
| `defects/exposed_rebar/05_rusted_rebars_german_bunkers_pointe_du_hoc_jpg.jpg` | Rusted rebars german bunkers Pointe du Hoc.jpg | Jebulon | CC0 | [Commons page](https://commons.wikimedia.org/wiki/File:Rusted_rebars_german_bunkers_Pointe_du_Hoc.jpg) |
| `defects/exposed_rebar/06_burst_column_jpg.jpg` | Burst column.JPG | Unknown | Public domain | [Commons page](https://commons.wikimedia.org/wiki/File:Burst_column.JPG) |
| `defects/exposed_rebar/07_close_up_view_of_segment_of_deteriorating_curb.jpg` | CLOSE-UP VIEW OF SEGMENT OF DETERIORATING CURB SHOWING EXPOSED REBAR, LOOKING NORTHEAST - Escalante River Bridge, Spanning Escalante River at State Route 12, 9.5 miles East of HAER UTAH,9-ESCA.V,1-10. | https://www.loc.gov/pictures/item/ut0420.photos.367690p | Public domain | [Commons page](https://commons.wikimedia.org/wiki/File:CLOSE-UP_VIEW_OF_SEGMENT_OF_DETERIORATING_CURB_SHOWING_EXPOSED_REBAR,_LOOKING_NORTHEAST_-_Escalante_River_Bridge,_Spanning_Escalante_River_at_State_Route_12,_9.5_miles_East_of_HAER_UTAH,9-ESCA.V,1-10.tif) |
| `defects/exposed_rebar/08_detail_of_eastern_abutment_showing_spalling_an.jpg` | DETAIL OF EASTERN ABUTMENT, SHOWING SPALLING AND EXPOSED REINFORCING BAR. - Big Conestoga Creek Bridge No. 12, Spanning Conestoga River at Farmersville Road (State Route 1010), HAER PA,36-BROTO.V,1-8. | Lowe, Jet | Public domain | [Commons page](https://commons.wikimedia.org/wiki/File:DETAIL_OF_EASTERN_ABUTMENT,_SHOWING_SPALLING_AND_EXPOSED_REINFORCING_BAR._-_Big_Conestoga_Creek_Bridge_No._12,_Spanning_Conestoga_River_at_Farmersville_Road_(State_Route_1010),_HAER_PA,36-BROTO.V,1-8.tif) |

### Earthquake-damaged walls (brick infill, masonry, plaster) — `wall_damage/` (8 images)

| File | Title | Author | Licence | Source |
| --- | --- | --- | --- | --- |
| `defects/wall_damage/01_arlington_house_north_wing_main_passage_lookin.jpg` | Arlington House - North Wing Main Passage - looking north - earthquake damage - 2011.jpg | Tim Evanson | CC BY-SA 2.0 | [Commons page](https://commons.wikimedia.org/wiki/File:Arlington_House_-_North_Wing_Main_Passage_-_looking_north_-_earthquake_damage_-_2011.jpg) |
| `defects/wall_damage/02_june_2022_afghanistan_earthquake_damage_4_jpg.jpg` | June 2022 Afghanistan earthquake damage 4.jpg | Tasnim News Agency | CC BY 4.0 | [Commons page](https://commons.wikimedia.org/wiki/File:June_2022_Afghanistan_earthquake_damage_4.jpg) |
| `defects/wall_damage/03_august_17_1999_izmit_earthquake_yuvacik_jpg.jpg` | August 17, 1999 Izmit earthquake Yuvacik.jpg | NOAA National Geophysical Data Center | Public domain | [Commons page](https://commons.wikimedia.org/wiki/File:August_17,_1999_Izmit_earthquake_Yuvacik.jpg) |
| `defects/wall_damage/04_201304_awajiearthquake_damage_temple_jpg.jpg` | 201304 AWAJIearthquake damage temple.JPG | T.shima | CC BY-SA 3.0 | [Commons page](https://commons.wikimedia.org/wiki/File:201304_AWAJIearthquake_damage_temple.JPG) |
| `defects/wall_damage/05_2017_puebla_earthquake_damage_in_house_3_jpg.jpg` | 2017 Puebla earthquake damage in house 3.jpg | Ericamack1986 | CC BY-SA 4.0 | [Commons page](https://commons.wikimedia.org/wiki/File:2017_Puebla_earthquake_damage_in_house_3.jpg) |
| `defects/wall_damage/06_nuwakot_durbar_after_earthquake_jpg.jpg` | Nuwakot Durbar after Earthquake.jpg | SusantBasnet14 | CC BY-SA 4.0 | [Commons page](https://commons.wikimedia.org/wiki/File:Nuwakot_Durbar_after_Earthquake.jpg) |
| `defects/wall_damage/07_arlington_house_main_hall_rear_doors_earthquak.jpg` | Arlington House - Main Hall - rear doors - earthquake damage - 2011.jpg | Tim Evanson | CC BY-SA 2.0 | [Commons page](https://commons.wikimedia.org/wiki/File:Arlington_House_-_Main_Hall_-_rear_doors_-_earthquake_damage_-_2011.jpg) |
| `defects/wall_damage/08_damage_in_kurtulus_mosque_after_the_7_8_magnit.jpg` | Damage in Kurtuluş Mosque after the 7.8 magnitude earthquake in Turkey.jpg | Orhan Erkılıç (VOA) | Public domain | [Commons page](https://commons.wikimedia.org/wiki/File:Damage_in_Kurtulu%C5%9F_Mosque_after_the_7.8_magnitude_earthquake_in_Turkey.jpg) |

### Collapsed and pancaked buildings — `collapse/` (8 images)

| File | Title | Author | Licence | Source |
| --- | --- | --- | --- | --- |
| `defects/collapse/01_cars_under_a_heavily_damaged_building_on_gazi_.jpg` | Cars under a heavily damaged building on Gazi Street after 7,8 magnitue earthquake in Turkey.jpg | Adem | CC BY-SA 4.0 | [Commons page](https://commons.wikimedia.org/wiki/File:Cars_under_a_heavily_damaged_building_on_Gazi_Street_after_7,8_magnitue_earthquake_in_Turkey.jpg) |
| `defects/collapse/02_a_heavily_damaged_building_on_gazi_street_jpg.jpg` | A heavily damaged building on Gazi Street.jpg | Adem | CC BY-SA 4.0 | [Commons page](https://commons.wikimedia.org/wiki/File:A_heavily_damaged_building_on_Gazi_Street.jpg) |
| `defects/collapse/03_2010_chile_earthquake_building_destroyed_in_co.jpg` | 2010 Chile earthquake - Building destroyed in Concepción.jpg | Claudio Núñez | CC BY-SA 2.0 | [Commons page](https://commons.wikimedia.org/wiki/File:2010_Chile_earthquake_-_Building_destroyed_in_Concepci%C3%B3n.jpg) |
| `defects/collapse/04_building_ruins_in_golbas_after_7_8_magnitude_e.jpg` | Building ruins in Gölbaşı after 7,8 magnitude earthquake in Turkiye.jpg | Adem | CC BY-SA 4.0 | [Commons page](https://commons.wikimedia.org/wiki/File:Building_ruins_in_G%C3%B6lba%C5%9F%C4%B1_after_7,8_magnitude_earthquake_in_Turkiye.jpg) |
| `defects/collapse/05_15bannkann_collapsed_jpg.jpg` | 15bannkann-collapsed.jpg | No machine-readable author provided. Hebi~commonswiki assumed (based on copyright claims). | CC BY-SA 2.5 | [Commons page](https://commons.wikimedia.org/wiki/File:15bannkann-collapsed.jpg) |
| `defects/collapse/06_collapsed_buildings_in_earthquake_hit_chautara.jpg` | Collapsed buildings in earthquake-hit Chautara, Nepal (16693413433) (2).jpg | DFID - UK Department for International Development | CC BY 2.0 | [Commons page](https://commons.wikimedia.org/wiki/File:Collapsed_buildings_in_earthquake-hit_Chautara,_Nepal_(16693413433)_(2).jpg) |
| `defects/collapse/07_a_building_wreck_in_samandag_district_hatay_jp.jpg` | A building wreck in Samandag district ,Hatay.jpg | VOA | Public domain | [Commons page](https://commons.wikimedia.org/wiki/File:A_building_wreck_in_Samandag_district_,Hatay.jpg) |
| `defects/collapse/08_ambato_earthquake_pelileo_ruins_jpg.jpg` | Ambato Earthquake - Pelileo Ruins.jpg | G. E. Lewis | Public domain | [Commons page](https://commons.wikimedia.org/wiki/File:Ambato_Earthquake_-_Pelileo_Ruins.jpg) |

### Earthquake-damaged streets with rubble — `street/` (6 images)

| File | Title | Author | Licence | Source |
| --- | --- | --- | --- | --- |
| `defects/street/01_2009_earthquake_damage_in_padang_11_jpg.jpg` | 2009 earthquake damage in Padang (11).JPG | D.W. Fisher-Freberg | CC BY-SA 3.0 | [Commons page](https://commons.wikimedia.org/wiki/File:2009_earthquake_damage_in_Padang_(11).JPG) |
| `defects/street/02_colombo_street_at_peterborough_looking_south_j.jpg` | Colombo Street at Peterborough looking south.jpg | Archives New Zealand from New Zealand | CC BY-SA 2.0 | [Commons page](https://commons.wikimedia.org/wiki/File:Colombo_Street_at_Peterborough_looking_south.jpg) |
| `defects/street/03_cars_under_a_heavily_damaged_building_on_golba.jpg` | Cars under a heavily damaged building on Gölbaşı after 7,8 magnitue earthquake in Turkey.jpg | Adem | CC BY-SA 4.0 | [Commons page](https://commons.wikimedia.org/wiki/File:Cars_under_a_heavily_damaged_building_on_G%C3%B6lba%C5%9F%C4%B1_after_7,8_magnitue_earthquake_in_Turkey.jpg) |
| `defects/street/04_an_unusable_car_after_7_8_magnitude_earthquake.jpg` | An unusable car after 7,8 magnitude earthquake in Turkiye.jpg | Adem | CC BY-SA 4.0 | [Commons page](https://commons.wikimedia.org/wiki/File:An_unusable_car_after_7,8_magnitude_earthquake_in_Turkiye.jpg) |
| `defects/street/05_shops_in_beckenham_damaged_by_the_quake_and_af.jpg` | Shops in Beckenham damaged by the quake and aftershocks.jpg | Greg O'Beirne | CC BY 2.0 | [Commons page](https://commons.wikimedia.org/wiki/File:Shops_in_Beckenham_damaged_by_the_quake_and_aftershocks.jpg) |
| `defects/street/06_colombo_kilmore_looking_south_jpg.jpg` | Colombo Kilmore looking south.JPG | Schwede66 | CC BY-SA 3.0 | [Commons page](https://commons.wikimedia.org/wiki/File:Colombo_Kilmore_looking_south.JPG) |

### Interiors of earthquake-damaged rooms — `interior/` (8 images)

| File | Title | Author | Licence | Source |
| --- | --- | --- | --- | --- |
| `defects/interior/01_interior_of_damaged_hospital_4479276796_jpg.jpg` | Interior of Damaged Hospital (4479276796).jpg | U.S. Geological Survey from Reston, VA, USA | Public domain | [Commons page](https://commons.wikimedia.org/wiki/File:Interior_of_Damaged_Hospital_(4479276796).jpg) |
| `defects/interior/02_interior_de_donde_esau_pichilemu_despues_de_te.jpg` | Interior de Donde Esaú, Pichilemu despues de terremoto.jpg | Diego Grez | CC BY-SA 2.0 | [Commons page](https://commons.wikimedia.org/wiki/File:Interior_de_Donde_Esa%C3%BA,_Pichilemu_despues_de_terremoto.jpg) |
| `defects/interior/03_interior_of_a_damaged_building_after_7_8_magni.jpg` | Interior of a damaged building after 7,8 magnitude earthquake in Turkiye.jpg | Adem | CC BY-SA 4.0 | [Commons page](https://commons.wikimedia.org/wiki/File:Interior_of_a_damaged_building_after_7,8_magnitude_earthquake_in_Turkiye.jpg) |
| `defects/interior/04_19950117_great_hanshin_awaji_earthquake_hd_my_.jpg` | -19950117 Great Hanshin-Awaji Earthquake (HD) - my room (4478744387).jpg | Masahiko OHKUBO from Kobe, Japan | CC BY 2.0 | [Commons page](https://commons.wikimedia.org/wiki/File:-19950117_Great_Hanshin-Awaji_Earthquake_(HD)_-_my_room_(4478744387).jpg) |
| `defects/interior/05_19950117_great_hanshin_awaji_earthquake_hd_my_.jpg` | -19950117 Great Hanshin-Awaji Earthquake (HD) - my sister's room (4479373154).jpg | Masahiko OHKUBO from Kobe, Japan | CC BY 2.0 | [Commons page](https://commons.wikimedia.org/wiki/File:-19950117_Great_Hanshin-Awaji_Earthquake_(HD)_-_my_sister%27s_room_(4479373154).jpg) |
| `defects/interior/06_1901_cheviot_earthquake_school_interior_jpg.jpg` | 1901 Cheviot earthquake school interior.jpg | New Zealand Graphic | Public domain | [Commons page](https://commons.wikimedia.org/wiki/File:1901_Cheviot_earthquake_school_interior.jpg) |
| `defects/interior/07_kadonowaki_elementary_school_interior_jpg.jpg` | Kadonowaki Elementary School interior.jpg | Yasu ( talk ) | CC BY-SA 3.0 | [Commons page](https://commons.wikimedia.org/wiki/File:Kadonowaki_Elementary_School_interior.jpg) |
| `defects/interior/08_recorrido_por_zona_afectada_de_jojutla_3654217.jpg` | Recorrido por zona afectada de Jojutla - 36542173483.jpg | Presidencia de la República Mexicana | CC BY 2.0 | [Commons page](https://commons.wikimedia.org/wiki/File:Recorrido_por_zona_afectada_de_Jojutla_-_36542173483.jpg) |

## 3. Earthquake damage video clips (Wikimedia Commons)

Each clip is the Commons **480p VP9 WebM transcode**, discovered with `prop=videoinfo` + `viprop=derivatives|url|extmetadata`. Every file was validated to begin with the EBML signature `1A 45 DF A3`, to be larger than 300 KB and to be no larger than 40 MB, and was confirmed to decode and report a duration in a browser.

| File | Title | Author | Licence | Duration | Source |
| --- | --- | --- | --- | --- | --- |
| `video/cam_01.webm` | Gaziantep'te Depremde 10 Katlı Bina Yıkıldı.webm | VOA | Public domain | 40.7 s | [Commons page](https://commons.wikimedia.org/wiki/File:Gaziantep'te_Depremde_10_Katlı_Bina_Yıkıldı.webm) |
| `video/cam_02.webm` | İskenderun'da Deprem Nedeniyle Yıkım.webm | VOA | Public domain | 113.2 s | [Commons page](https://commons.wikimedia.org/wiki/File:İskenderun'da_Deprem_Nedeniyle_Yıkım.webm) |
| `video/cam_03.webm` | Depremden Sonra İskenderun Limanında Yangın.webm | VOA | Public domain | 47.6 s | [Commons page](https://commons.wikimedia.org/wiki/File:Depremden_Sonra_İskenderun_Limanında_Yangın.webm) |
| `video/cam_04.webm` | Tarihi Antep Kalesi Depremde Zarar Gördü.webm | VOA | Public domain | 82.6 s | [Commons page](https://commons.wikimedia.org/wiki/File:Tarihi_Antep_Kalesi_Depremde_Zarar_Gördü.webm) |
| `video/cam_05.webm` | 2023-02-09 Turkey earthquake UK ISAR team rescue woman in Hatay.webm | Foreign Commonwealth and Development Office | CC BY 2.0 | 31.8 s | [Commons page](https://commons.wikimedia.org/wiki/File:2023-02-09_Turkey_earthquake_UK_ISAR_team_rescue_woman_in_Hatay.webm) |
| `video/cam_06.webm` | Emergency Service of Ukraine conducts search and rescue work in Hatay Province (2023-02-16) 01.webm | State Emergency Service of Ukraine | CC BY 4.0 | 61.8 s | [Commons page](https://commons.wikimedia.org/wiki/File:Emergency_Service_of_Ukraine_conducts_search_and_rescue_work_in_Hatay_Province_(2023-02-16)_01.webm) |
| `video/cam_07.webm` | Japanese ambulances in Sendai immediately after the 2011 earthquake off the Pacific coast of Tōhoku.ogv | お笑い集団ティーライズ | CC BY 3.0 | 34.7 s | [Commons page](https://commons.wikimedia.org/wiki/File:Japanese_ambulances_in_Sendai_immediately_after_the_2011_earthquake_off_the_Pacific_coast_of_Tōhoku.ogv) |
| `video/cam_08.webm` | Terremoto de Venezuela en el exterior.webm | CCTV | Public domain | 49.3 s | [Commons page](https://commons.wikimedia.org/wiki/File:Terremoto_de_Venezuela_en_el_exterior.webm) |

### What each clip shows

- `video/cam_01.webm` — Handheld night footage of a ten-storey residential building collapsing in Gaziantep during the 6 February 2023 earthquake.
- `video/cam_02.webm` — People walking across a vast field of collapsed concrete and floor-slab rubble in Iskenderun after the 2023 Turkey earthquake.
- `video/cam_03.webm` — Night footage of a large fire and smoke plume at Iskenderun port following the 2023 Turkey earthquake.
- `video/cam_04.webm` — Damaged apartment blocks and a debris-strewn street in Gaziantep after the 2023 Gaziantep-Kahramanmaras earthquake.
- `video/cam_05.webm` — UK ISAR search-and-rescue team in red gear lifting through collapsed rubble in Hatay after the 2023 Turkey earthquake.
- `video/cam_06.webm` — Collapsed residential building blocking a street in Hatay Province after the 2023 Turkey earthquake.
- `video/cam_07.webm` — Ambulances driving along a damaged street in Sendai in the aftermath of the 2011 Tohoku earthquake.
- `video/cam_08.webm` — Elevated view over a plaza and surrounding buildings during the Venezuela earthquake.

## Appendix: every file in this folder

| Path | Size |
| --- | --- |
| `cracks/crack_001.jpg` | 56 KB |
| `cracks/crack_001_mask.png` | 3 KB |
| `cracks/crack_002.jpg` | 86 KB |
| `cracks/crack_002_mask.png` | 3 KB |
| `cracks/crack_003.jpg` | 70 KB |
| `cracks/crack_003_mask.png` | 3 KB |
| `cracks/crack_004.jpg` | 78 KB |
| `cracks/crack_004_mask.png` | 3 KB |
| `cracks/crack_005.jpg` | 118 KB |
| `cracks/crack_005_mask.png` | 5 KB |
| `cracks/crack_006.jpg` | 105 KB |
| `cracks/crack_006_mask.png` | 2 KB |
| `cracks/crack_007.jpg` | 72 KB |
| `cracks/crack_007_mask.png` | 1 KB |
| `cracks/crack_008.jpg` | 85 KB |
| `cracks/crack_008_mask.png` | 2 KB |
| `cracks/crack_009.jpg` | 93 KB |
| `cracks/crack_009_mask.png` | 2 KB |
| `cracks/crack_010.jpg` | 90 KB |
| `cracks/crack_010_mask.png` | 2 KB |
| `cracks/crack_011.jpg` | 86 KB |
| `cracks/crack_011_mask.png` | 2 KB |
| `cracks/crack_012.jpg` | 61 KB |
| `cracks/crack_012_mask.png` | 3 KB |
| `cracks/crack_013.jpg` | 97 KB |
| `cracks/crack_013_mask.png` | 2 KB |
| `cracks/crack_014.jpg` | 124 KB |
| `cracks/crack_014_mask.png` | 2 KB |
| `cracks/crack_015.jpg` | 30 KB |
| `cracks/crack_015_mask.png` | 2 KB |
| `cracks/crack_016.jpg` | 49 KB |
| `cracks/crack_016_mask.png` | 2 KB |
| `cracks/crack_017.jpg` | 55 KB |
| `cracks/crack_017_mask.png` | 2 KB |
| `cracks/crack_018.jpg` | 101 KB |
| `cracks/crack_018_mask.png` | 2 KB |
| `cracks/crack_019.jpg` | 84 KB |
| `cracks/crack_019_mask.png` | 2 KB |
| `cracks/crack_020.jpg` | 105 KB |
| `cracks/crack_020_mask.png` | 2 KB |
| `cracks/crack_021.jpg` | 102 KB |
| `cracks/crack_021_mask.png` | 2 KB |
| `cracks/crack_022.jpg` | 73 KB |
| `cracks/crack_022_mask.png` | 1 KB |
| `cracks/crack_023.jpg` | 45 KB |
| `cracks/crack_023_mask.png` | 1 KB |
| `cracks/crack_024.jpg` | 55 KB |
| `cracks/crack_024_mask.png` | 2 KB |
| `cracks/crack_025.jpg` | 40 KB |
| `cracks/crack_025_mask.png` | 2 KB |
| `cracks/crack_026.jpg` | 36 KB |
| `cracks/crack_026_mask.png` | 1 KB |
| `cracks/crack_027.jpg` | 34 KB |
| `cracks/crack_027_mask.png` | 2 KB |
| `cracks/crack_028.jpg` | 47 KB |
| `cracks/crack_028_mask.png` | 2 KB |
| `cracks/crack_029.jpg` | 54 KB |
| `cracks/crack_029_mask.png` | 2 KB |
| `cracks/crack_030.jpg` | 45 KB |
| `cracks/crack_030_mask.png` | 1 KB |
| `cracks/crack_031.jpg` | 36 KB |
| `cracks/crack_031_mask.png` | 2 KB |
| `cracks/crack_032.jpg` | 80 KB |
| `cracks/crack_032_mask.png` | 2 KB |
| `cracks/crack_033.jpg` | 38 KB |
| `cracks/crack_033_mask.png` | 2 KB |
| `cracks/crack_034.jpg` | 47 KB |
| `cracks/crack_034_mask.png` | 1 KB |
| `cracks/crack_035.jpg` | 50 KB |
| `cracks/crack_035_mask.png` | 1 KB |
| `cracks/crack_036.jpg` | 45 KB |
| `cracks/crack_036_mask.png` | 1 KB |
| `cracks/crack_037.jpg` | 51 KB |
| `cracks/crack_037_mask.png` | 2 KB |
| `cracks/crack_038.jpg` | 60 KB |
| `cracks/crack_038_mask.png` | 2 KB |
| `cracks/crack_039.jpg` | 43 KB |
| `cracks/crack_039_mask.png` | 2 KB |
| `cracks/crack_040.jpg` | 30 KB |
| `cracks/crack_040_mask.png` | 2 KB |
| `defects/collapse/01_cars_under_a_heavily_damaged_building_on_gazi_.jpg` | 188 KB |
| `defects/collapse/02_a_heavily_damaged_building_on_gazi_street_jpg.jpg` | 258 KB |
| `defects/collapse/03_2010_chile_earthquake_building_destroyed_in_co.jpg` | 167 KB |
| `defects/collapse/04_building_ruins_in_golbas_after_7_8_magnitude_e.jpg` | 262 KB |
| `defects/collapse/05_15bannkann_collapsed_jpg.jpg` | 197 KB |
| `defects/collapse/06_collapsed_buildings_in_earthquake_hit_chautara.jpg` | 207 KB |
| `defects/collapse/07_a_building_wreck_in_samandag_district_hatay_jp.jpg` | 104 KB |
| `defects/collapse/08_ambato_earthquake_pelileo_ruins_jpg.jpg` | 241 KB |
| `defects/exposed_rebar/01_broken_concrete_parking_chock_with_exposed_reb.jpg` | 280 KB |
| `defects/exposed_rebar/02_cracked_concrete_and_rebar_jpg.jpg` | 345 KB |
| `defects/exposed_rebar/03_reinforced_concrete_rusted_rebars_german_bunke.jpg` | 303 KB |
| `defects/exposed_rebar/04_exposed_rebar_jpg.jpg` | 118 KB |
| `defects/exposed_rebar/05_rusted_rebars_german_bunkers_pointe_du_hoc_jpg.jpg` | 370 KB |
| `defects/exposed_rebar/06_burst_column_jpg.jpg` | 167 KB |
| `defects/exposed_rebar/07_close_up_view_of_segment_of_deteriorating_curb.jpg` | 231 KB |
| `defects/exposed_rebar/08_detail_of_eastern_abutment_showing_spalling_an.jpg` | 167 KB |
| `defects/interior/01_interior_of_damaged_hospital_4479276796_jpg.jpg` | 135 KB |
| `defects/interior/02_interior_de_donde_esau_pichilemu_despues_de_te.jpg` | 194 KB |
| `defects/interior/03_interior_of_a_damaged_building_after_7_8_magni.jpg` | 186 KB |
| `defects/interior/04_19950117_great_hanshin_awaji_earthquake_hd_my_.jpg` | 175 KB |
| `defects/interior/05_19950117_great_hanshin_awaji_earthquake_hd_my_.jpg` | 141 KB |
| `defects/interior/06_1901_cheviot_earthquake_school_interior_jpg.jpg` | 124 KB |
| `defects/interior/07_kadonowaki_elementary_school_interior_jpg.jpg` | 195 KB |
| `defects/interior/08_recorrido_por_zona_afectada_de_jojutla_3654217.jpg` | 208 KB |
| `defects/spalling/01_spalling_concrete_on_the_pier_columns_jpg.jpg` | 165 KB |
| `defects/spalling/02_concrete_spalling_caused_by_oxide_jacking_at_t.jpg` | 107 KB |
| `defects/spalling/03_concrete_spall_interior_of_unit_jpg.jpg` | 56 KB |
| `defects/spalling/04_lewis_river_bridge_spalling_concrete_422236300.jpg` | 133 KB |
| `defects/spalling/05_northeast_entrance_road_bridge_with_spalling_c.jpg` | 244 KB |
| `defects/spalling/06_spalling_concrete_below_a167_m_sandyford_road_.jpg` | 153 KB |
| `defects/spalling/07_concrete_deterioration_at_northwest_stair_at_d.jpg` | 283 KB |
| `defects/spalling/08_view_under_crown_point_viaduct_note_spalling_c.jpg` | 186 KB |
| `defects/street/01_2009_earthquake_damage_in_padang_11_jpg.jpg` | 251 KB |
| `defects/street/02_colombo_street_at_peterborough_looking_south_j.jpg` | 268 KB |
| `defects/street/03_cars_under_a_heavily_damaged_building_on_golba.jpg` | 244 KB |
| `defects/street/04_an_unusable_car_after_7_8_magnitude_earthquake.jpg` | 333 KB |
| `defects/street/05_shops_in_beckenham_damaged_by_the_quake_and_af.jpg` | 223 KB |
| `defects/street/06_colombo_kilmore_looking_south_jpg.jpg` | 198 KB |
| `defects/wall_damage/01_arlington_house_north_wing_main_passage_lookin.jpg` | 90 KB |
| `defects/wall_damage/02_june_2022_afghanistan_earthquake_damage_4_jpg.jpg` | 108 KB |
| `defects/wall_damage/03_august_17_1999_izmit_earthquake_yuvacik_jpg.jpg` | 117 KB |
| `defects/wall_damage/04_201304_awajiearthquake_damage_temple_jpg.jpg` | 162 KB |
| `defects/wall_damage/05_2017_puebla_earthquake_damage_in_house_3_jpg.jpg` | 98 KB |
| `defects/wall_damage/06_nuwakot_durbar_after_earthquake_jpg.jpg` | 143 KB |
| `defects/wall_damage/07_arlington_house_main_hall_rear_doors_earthquak.jpg` | 102 KB |
| `defects/wall_damage/08_damage_in_kurtulus_mosque_after_the_7_8_magnit.jpg` | 241 KB |
| `video/cam_01.webm` | 3,282 KB |
| `video/cam_02.webm` | 14,722 KB |
| `video/cam_03.webm` | 2,286 KB |
| `video/cam_04.webm` | 11,719 KB |
| `video/cam_05.webm` | 5,024 KB |
| `video/cam_06.webm` | 9,814 KB |
| `video/cam_07.webm` | 5,533 KB |
| `video/cam_08.webm` | 5,166 KB |
| **total media** | **67.5 MB** |

