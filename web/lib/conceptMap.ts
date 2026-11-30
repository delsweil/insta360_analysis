// Klickbare Felder auf dem Bild "Konzepte: Im Ballbesitz" (public/spielmodell/map-ballbesitz.jpg, 1804 × 1020 Pixel).
// Jedes Feld: Konzept-ID und Rechteck in Bildpixeln [x1, y1, x2, y2].

export const MAP_BALLBESITZ = { src: '/spielmodell/map-ballbesitz.jpg', width: 1804, height: 1020 }

export type Hotspot = { id: string; box: [number, number, number, number] }

export const HOTSPOTS_BALLBESITZ: Hotspot[] = [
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
