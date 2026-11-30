// Klickbare Felder auf den Bildern "Konzepte: Im Ballbesitz" / "Ohne Ball" (public/spielmodell/map-*.jpg).
// Jedes Feld: Konzept-ID und Rechteck in Bildpixeln [x1, y1, x2, y2].

import type { PhaseId } from './gameModel'

export type Hotspot = { id: string; box: [number, number, number, number] }
export type ConceptMap = { src: string; width: number; height: number; hotspots: Hotspot[] }

const HOTSPOTS_BALLBESITZ: Hotspot[] = [
  // Aufbau
  { id: 'bb-k-hoehe-avs', box: [478, 170, 602, 210] },
  { id: 'bb-k-diagonale', box: [298, 304, 418, 374] },
  { id: 'bb-k-gegnerdruck', box: [380, 396, 618, 468] },
  { id: 'bb-k-tw-ueberzahl', box: [268, 436, 376, 692] },
  { id: 'bb-k-druck-aufsaugen', box: [392, 596, 626, 704] },
  { id: 'bb-k-breite-ivs', box: [314, 756, 430, 792] },
  { id: 'bb-k-breite-nutzen', box: [630, 464, 666, 618] },
  { id: 'bb-k-scannen', box: [658, 710, 898, 818] },
  { id: 'bb-k-verlagerung', box: [528, 896, 724, 968] },
  { id: 'bb-k-tiefe', box: [833, 866, 977, 902] },
  // Kreieren
  { id: 'bb-k-max2', box: [698, 206, 892, 312] },
  { id: 'bb-k-durch-ketten', box: [794, 343, 988, 412] },
  { id: 'bb-k-raute', box: [740, 522, 890, 594] },
  { id: 'bb-k-dritter', box: [918, 416, 1128, 540] },
  { id: 'bb-k-bewegung-ketten', box: [973, 590, 1188, 697] },
  { id: 'bb-k-rotieren', box: [1023, 723, 1148, 794] },
  // Abschluss
  { id: 'bb-k-dreiecke', box: [1006, 210, 1182, 282] },
  { id: 'bb-k-halbraum', box: [1125, 343, 1327, 377] },
  { id: 'bb-k-1gg1', box: [1376, 186, 1472, 294] },
  { id: 'bb-k-strafraum', box: [1316, 386, 1545, 420] },
  { id: 'bb-k-laeufe-tiefe', box: [1133, 505, 1332, 542] },
  { id: 'bb-k-flanken-tw', box: [1390, 464, 1500, 664] },
  { id: 'bb-k-bahnen', box: [1191, 893, 1332, 964] },
  // Prinzipien am Rand
  { id: 'bb-p-zusammen', box: [80, 215, 150, 885] },     // „Als Einheit angreifen"
  { id: 'bb-p-taktisch', box: [1596, 295, 1752, 805] },  // „Auf Besitzverlust vorbereitet sein"
]

const HOTSPOTS_OHNEBALL: Hotspot[] = [
  // Tiefer Block
  { id: 'ob-k-zentrum', box: [596, 176, 802, 208] },
  { id: 'ob-k-rausschieben', box: [478, 278, 770, 344] },
  { id: 'ob-k-fuessen', box: [264, 338, 440, 404] },
  { id: 'ob-k-viele', box: [320, 518, 456, 622] },
  { id: 'ob-k-keine-schuesse', box: [486, 380, 548, 760] },
  { id: 'ob-k-flanken', box: [314, 830, 440, 900] },
  { id: 'ob-k-aussen', box: [544, 842, 786, 878] },
  // Mittel-Block
  { id: 'ob-k-schieben', box: [796, 294, 1028, 396] },
  { id: 'ob-k-abstaende', box: [704, 470, 810, 692] },
  { id: 'ob-k-letzte-linie', box: [872, 398, 932, 712] },
  { id: 'ob-k-deckung-balance', box: [946, 450, 1094, 518] },
  { id: 'ob-k-gegenpressing', box: [938, 598, 1104, 666] },
  // Hohes Pressing
  { id: 'ob-k-risiko', box: [1184, 152, 1522, 188] },
  { id: 'ob-k-pressing-team', box: [1210, 256, 1412, 292] },
  { id: 'ob-k-blocken', box: [1113, 378, 1355, 410] },
  { id: 'ob-k-pressing-faelle', box: [1140, 530, 1310, 564] },
  { id: 'ob-k-ausloeser', box: [1124, 715, 1336, 749] },
  { id: 'ob-k-deckungsschatten', box: [1404, 410, 1444, 696] },
  { id: 'ob-k-tw-zumachen', box: [1490, 486, 1526, 638] },
  { id: 'ob-k-ball-pressing', box: [1228, 810, 1426, 878] },
  { id: 'ob-k-aussenlinie', box: [962, 890, 1278, 958] },
]

export const CONCEPT_MAPS: Partial<Record<PhaseId, ConceptMap>> = {
  ballbesitz: { src: '/spielmodell/map-ballbesitz.jpg', width: 1804, height: 1020, hotspots: HOTSPOTS_BALLBESITZ },
  ohneball: { src: '/spielmodell/map-ohneball.jpg', width: 1804, height: 1018, hotspots: HOTSPOTS_OHNEBALL },
}
