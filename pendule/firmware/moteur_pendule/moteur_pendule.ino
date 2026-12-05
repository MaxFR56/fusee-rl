// Pendule (13/11/2026) : copie du firmware banc prod v1, jauge NAU7802 facultative (absente sur le pendule). Banc de poussée — firmware de production v1 (02/11/2026), ESP32-S3 Freenove, FQBN esp32:esp32:esp32s3:CDCOnBoot=cdc
//
// Matériel : ESC AM32 en DShot300 (RMT, GPIO21) avec télémétrie KISS (pastille T -> GPIO38) ; jauge NAU7802 (SDA 1, SCL 14, I2C 400 kHz) ;
//            bus 12 V lu par FZ0430 (S -> GPIO3) ; hacheur de freinage XY-MOS (TRIG -> GPIO47) + résistance 2 Ω / 50 W.
// Protections (validées au banc sur RD6012W et LRS-100-12, 01-02/11) :
//   - gaz plafonné à MAX_PM = 90 % ; rampe de montée 5 pour mille/ms, de descente 15 pour mille/ms (sortie vers l'ESC) ;
//   - hacheur armé 500 ms après une baisse de gaz : ON >= 12,5 V (au moins 15 ms), OFF <= 12,2 V ; ON forcé >= 13,5 V ; ON > 1 s -> coupé, reprise 5 s après ;
//   - chien de garde 500 ms (boucle ET tâche DShot) : gaz 0 sans ordre ; écriture série non bloquante (PC muet ne fige rien).
// Série 115200, une commande par ligne :
//   g<pm> gaz (0-1000, plafonné), à répéter < 500 ms | s stop | t tare | r<sps> cadence jauge (10/20/40/80/320, moteur arrêté) | k compteurs télémétrie | p ping
//   h? état | h0 / h1 hacheur forcé OFF / auto | hp<ms> impulsion (<= 500 ms, passe en mode 0) | hk<a>,<b> étalonnage V = a*V_pin + b
//   hc<V_ON>,<V_OFF>,<V_SECU>,<MIN_MS>,<FF_MS>,<FF_DPM> seuils | hr<pm/ms> rampe de descente | hm<pm/ms> rampe de montée (0 = sans : essais d'identification)
//   hx arme l'enregistreur rapide (~8 kHz, 4000 échantillons, figé 300 ms après une baisse de gaz) | hd le vide (#X,t_us,mV,on,gaz%)
// Sorties : CSV ms,gaz_pm,g,mv_moy,mv_max (80 Hz) ; #T,ms,erpm,V,A,temp (télémétrie ~200 Hz) ; #H,ms,on,V (hacheur) ; #hacheur …, #rampe, #montee.
// Les réglages h… sont en RAM : un redémarrage remet ceux de ce fichier.
#define VERSION "moteur_pendule v5 (enregistrement rapide, compteur corrige) 2026-11-14"
// Débattement autorisé (relevé à la main le 13/11 : 901 à 3205), marge de ~2° : 925 (−102,3°) à 3180 (+96,0°) / centre 2088
const int SERVO_MIN = 925, SERVO_MAX = 3180;
int SERVO_VIT = 0, SERVO_ACC = 0;   // 0 = maximum du servo (~530 °/s mesurés) ; « vv<vit>,<acc> » pour changer (pas/s, 0-254)
#include "driver/pulse_cnt.h"
pcnt_unit_handle_t uCod = NULL;
// 14/11 : avec accum_count, pcnt_unit_get_count() inclut déjà les débordements (points de veille ±20000) : ne rien ajouter
// (v2-v4 ajoutaient en plus les débordements : saut faux de 20000 pas tous les 8,3 tours).
long codPas() { int c = 0; pcnt_unit_get_count(uCod, &c); return (long)c; }
bool logRapide = false;   // « l1 » / « l0 » : #C à 500 Hz (codeur), #S à 100 Hz (servo), #A à chaque commande
// télémétrie servo lue toutes les 50 ms (adresses 56-70)
int sv[8] = {-1, 0, 0, 0, 0, 0, 0, 0};   // pos, vitesse, charge, mA, dV, temp, statut, bouge
uint32_t svErr = 0;
#include <Wire.h>
#include <Adafruit_NAU7802.h>

#define PIN_ESC 21
const int MAX_PM = 900;          // 02/11 : plafond 90 % (LRS-100-12 : 100 % la fait disjoncter après ~140 ms ; 90 % = 500 g)
const double K = 391.72;         // comptes/g (étalonnage 20/10)
Adafruit_NAU7802 nau;
bool jaugeOk = false;   // pendule : jauge absente
double zero = 0;
volatile int gaz = 0;                     // pour mille
uint32_t dernierOrdre = 0, dernierAdc = 0;
uint32_t adcSom = 0, adcN = 0, adcMax = 0;
#define PIN_VBUS 3
// Hacheur de freinage (01/11) : XY-MOS TRIG -> GPIO47, mesure du bus par FZ0430 (S -> GPIO3).
//   V_bus = HA * V_pin + HB (FZ0430 : 30 k / 7,5 k -> rapport 5 nominal)
//   modes : 0 = forcé OFF, 1 = auto (défaut au démarrage, validé le 01/11) (ON >= V_ON, OFF <= V_OFF après H_MIN_MS), impulsion manuelle « hp<ms> »
//   sécurité : ON en continu plus de H_MAX_MS -> OFF + mode 0, puis mode 1 de nouveau 5 s après (l'alim tient le bus haut, pas le freinage)
#define PIN_HACH 47
double HA = 5.042, HB = 0.074;   // étalonné le 01/11 contre la RD6012W (8-13 V, résidus < 0,01 V)
double V_ON = 12.5, V_OFF = 12.2;   // 12,35 se déclenchait sur l'ondulation à l'accélération (bus tombé à 8,7 V)
double V_SECU = 13.5;     // au-dessus : ON quel que soit le gaz
const uint32_t H_ARME_MS = 500; // auto armé seulement pendant 500 ms après une baisse de gaz (seul cas de récupération) :
                                // à 75 % (7,4 A) l'ondulation dépassait 12,5 V et le hacheur tirait le bus à 10 V
int gazPrec = 0; uint32_t tBaisse = 0;
// Anticipation : une baisse de gaz >= FF_DPM pour mille allume le hacheur tout de suite, au moins FF_MS (0 = désactivé)
uint32_t FF_MS = 0; int FF_DPM = 100; uint32_t hTenir = 0;
// Enregistreur rapide (01/11) : anneau de NCAP échantillons bruts ; « hx » arme, figé 300 ms après la baisse de gaz suivante ; « hd » vide
#define NCAP 4000
struct Ech { uint32_t t; uint16_t mv; uint8_t on; uint8_t g; };
Ech cap[NCAP]; int capI = 0; bool capArme = false, capFige = false; uint32_t capFin = 0;
uint32_t nBoucle = 0, gapMax = 0, tBoucle = 0, tStat = 0;
uint32_t H_MIN_MS = 15;   // ON mini : couvre toute la décélération (11-14 ms) ; 2 ms donnait des dents de scie jusqu'à 14,5 V
const uint32_t H_MAX_MS = 1000;
int hMode = 1; bool hOn = false; uint32_t hDebut = 0, hFinImpulsion = 0, hReprise = 0; double vFilt = 0;
void hacheur(bool on) {
  if (on == hOn) return;
  hOn = on; digitalWrite(PIN_HACH, on); if (on) hDebut = millis();
  Serial.printf("#H,%lu,%d,%.2f\n", millis(), on, vFilt);
}
// Télémétrie AM32 (« 30ms Telemetry », trames KISS de 10 octets à 115200 bauds) : pastille T de l'ESC -> GPIO38.
// (GPIO16 est pris par la caméra de la Freenove ; 38 = lecteur microSD, libre sans carte.)
#define PIN_TLM 38
uint8_t tlm[10]; int tlmN = 0; uint32_t tlmOk = 0, tlmBad = 0;
uint8_t crc8u(uint8_t c, uint8_t seed) { uint8_t u = c ^ seed; for (int i = 0; i < 8; i++) u = (u & 0x80) ? 0x07 ^ (u << 1) : (u << 1); return u; }
uint8_t crc8(const uint8_t *b, int n) { uint8_t c = 0; for (int i = 0; i < n; i++) c = crc8u(b[i], c); return c; }

// 28/10 : commande en DShot300 (RMT) ; le bit de télémétrie est mis toutes les TLM_MS : l'ESC AM32 répond par une
// trame KISS sur la pastille T (GPIO38). Le PWM 400 Hz (LEDC) reste dans envoyerPWM, inutilisé.
const uint32_t TLM_MS = 5;
rmt_data_t trame[16];
void envoyerDShot(uint16_t v, bool t) {
  uint16_t p = (v << 1) | (t ? 1 : 0);
  uint16_t crc = (p ^ (p >> 4) ^ (p >> 8)) & 0x0F;
  p = (p << 4) | crc;
  for (int i = 0; i < 16; i++) {
    bool b = p & (0x8000 >> i);
    trame[i].level0 = 1; trame[i].duration0 = b ? 25 : 12;
    trame[i].level1 = 0; trame[i].duration1 = b ? 8 : 21;
  }
  rmtWrite(PIN_ESC, trame, 16, RMT_WAIT_FOR_EVER);
}
// Rampe de descente (01/11) : la sortie vers l'ESC baisse d'au plus DESC_PM pour mille par ms (0 = pas de limite) ; la montée est immédiate
volatile int DESC_PM = 15; volatile int MONT_PM = 5; volatile int gazSortie = 0;
// Rampes par défaut (02/11, sur la LRS-100-12) : montée 5 pm/ms (50 -> 90 % d'un coup ou à 20 pm/ms fait disjoncter la LRS ; 80 % de la poussée en 140 ms quand même),
// descente 15 pm/ms (pics 12,8-13,1 V, creux >= 10,9 V ; 25 pm/ms donnait 14,1 V sur 90 -> 0). « hr0 » / « hm0 » pour les essais d'identification.
// tâche dédiée (cœur 0) : une trame toutes les 1 ms, même pendant une tare (lire() bloque la boucle)
void tacheDShot(void *) {
  uint32_t tDem = 0;
  for (;;) {
    bool dem = millis() - tDem >= TLM_MS;
    if (dem) tDem = millis();
    int g = gaz, gs = gazSortie;
    if (millis() - dernierOrdre > 500) g = 0;   // 02/11 : chien de garde aussi ici, au cas où la boucle principale se fige
    if (DESC_PM > 0 && g < gs - DESC_PM) g = gs - DESC_PM;
    if (MONT_PM > 0 && g > gs + MONT_PM) g = gs + MONT_PM;
    gazSortie = g;
    envoyerDShot(g == 0 ? 0 : 48 + (uint32_t)g * 1999 / 1000, dem);
    vTaskDelay(1);
  }
}
void envoyerPWM(int pm) {                  // 1000 µs + pm µs, période 2500 µs, 14 bits (maximum du S3)
  ledcWrite(PIN_ESC, (uint32_t)16383 * (1000 + pm) / 2500);
}
long lire(int n) { double s = 0; int i = 0; while (i < n) { if (nau.available()) { s += nau.read(); i++; } } return (long)(s / n); }


// --- Servo ST3025 (13/11) : bus par l'adaptateur Waveshare, Serial2 à 1 Mbit/s, RX 41 / TX 42, ID 1.
//   v<pos> : couple ON + consigne (pas bruts, limitée à SERVO_MIN-MAX, pleine vitesse) | vo : couple OFF | vp : position | vv<vit>,<acc> | ve : limites EEPROM
const uint8_t SID = 1;
void sEnv(uint8_t ins, const uint8_t *p, uint8_t n) {
  uint8_t len = n + 2, sm = SID + len + ins; while (Serial2.available()) Serial2.read();
  uint8_t b[24] = {0xFF, 0xFF, SID, len, ins}; int k = 5;
  for (int i = 0; i < n; i++) { b[k++] = p[i]; sm += p[i]; } b[k++] = ~sm; Serial2.write(b, k); Serial2.flush();
}
int sLire(uint8_t *o, int n) {
  uint8_t b[32]; int k = 0; uint32_t t0 = micros();
  while (micros() - t0 < 3000 && k < 32) { if (Serial2.available()) b[k++] = Serial2.read(); if (k >= 6 + n && b[0] == 0xFF) break; }
  for (int i = 0; i + 5 + n < k; i++) if (b[i] == 0xFF && b[i+1] == 0xFF && b[i+2] == SID && b[i+3] == n + 2) {
    uint8_t sm = b[i+2] + b[i+3] + b[i+4]; for (int j = 0; j < n; j++) { o[j] = b[i+5+j]; sm += o[j]; }
    if ((uint8_t)~sm == b[i+5+n]) return 0; }
  return -1;
}
void sEcr(uint8_t adr, const uint8_t *d, uint8_t n) { uint8_t p[12]; p[0] = adr; memcpy(p + 1, d, n); sEnv(0x03, p, n + 1); uint8_t x; sLire(&x, 0); }
int sPos() { uint8_t p[2] = {56, 2}, r[2]; sEnv(0x02, p, 2); return sLire(r, 2) < 0 ? -1 : (r[0] | (r[1] << 8)); }
void sViser(int pos) {
  pos = constrain(pos, SERVO_MIN, SERVO_MAX); uint8_t un = 1; sEcr(40, &un, 1);
  uint8_t d[7] = {(uint8_t)SERVO_ACC, (uint8_t)(pos & 0xFF), (uint8_t)(pos >> 8), 0, 0, (uint8_t)(SERVO_VIT & 0xFF), (uint8_t)(SERVO_VIT >> 8)}; sEcr(41, d, 7);
}

int sgn(int v, int bit) { return (v & (1 << bit)) ? -(v & ((1 << bit) - 1)) : v; }
void sTelemetrie() {
  uint8_t p[2] = {56, 15}, r[15]; sEnv(0x02, p, 2);
  if (sLire(r, 15) < 0) { svErr++; return; }
  sv[0] = r[0] | (r[1] << 8); sv[1] = sgn(r[2] | (r[3] << 8), 15); sv[2] = sgn(r[4] | (r[5] << 8), 10);
  sv[3] = (int)(sgn(r[13] | (r[14] << 8), 15) * 6.5); sv[4] = r[6]; sv[5] = r[7]; sv[6] = r[9]; sv[7] = r[10];
}

String ligne;
void traiter(String c) {
  c.trim(); if (!c.length()) return;
  dernierOrdre = millis();
  if (logRapide) Serial.printf("#A,%lu,%s\n", micros(), c.c_str());
  if (c == "l1") { logRapide = true; Serial.println("#log rapide 1"); return; }
  if (c == "l0") { logRapide = false; Serial.println("#log rapide 0"); return; }
  if (c[0] == 'g') { int v = c.substring(1).toInt(); gaz = constrain(v, 0, MAX_PM); }
  else if (c[0] == 's') gaz = 0;
  else if (c[0] == 't') { if (gaz == 0 && jaugeOk) zero = lire(40); Serial.println("#tare"); }
  else if (c[0] == 'r' && gaz == 0 && jaugeOk) {
    int r = c.substring(1).toInt();
    nau.setRate(r >= 320 ? NAU7802_RATE_320SPS : r >= 80 ? NAU7802_RATE_80SPS : r >= 40 ? NAU7802_RATE_40SPS : r >= 20 ? NAU7802_RATE_20SPS : NAU7802_RATE_10SPS);
    for (int i = 0; i < 10; i++) { while (!nau.available()) delay(1); nau.read(); }
    zero = lire(40); Serial.printf("#cadence %d\n", r);
  }
  else if (c[0] == 'v') {
    if (c[1] == 'o') { uint8_t z = 0; sEcr(40, &z, 1); Serial.println("#servo libre"); }
    else if (c[1] == 'p') Serial.printf("#servo pos %d\n", sPos());
    else if (c[1] == 'v') { int i = c.indexOf(','); SERVO_VIT = c.substring(2, i < 0 ? c.length() : i).toInt(); if (i > 0) SERVO_ACC = c.substring(i + 1).toInt(); Serial.printf("#servo vitesse %d acc %d\n", SERVO_VIT, SERVO_ACC); }
    else if (c[1] == 'e') {   // ve : écrit les limites d'angle dans l'EEPROM du servo (adresses 9 et 11), puis relit
      uint8_t z = 0, u = 1, d[2]; sEcr(55, &z, 1);
      d[0] = SERVO_MIN & 0xFF; d[1] = SERVO_MIN >> 8; sEcr(9, d, 2); d[0] = SERVO_MAX & 0xFF; d[1] = SERVO_MAX >> 8; sEcr(11, d, 2);
      sEcr(55, &u, 1); delay(20);
      uint8_t p[2] = {9, 4}, r[4]; sEnv(0x02, p, 2);
      if (sLire(r, 4) == 0) Serial.printf("#servo limites EEPROM %d %d\n", r[0] | (r[1] << 8), r[2] | (r[3] << 8)); else Serial.println("#servo limites : lecture echouee");
    }
    else { int q = c.substring(1).toInt(); sViser(q); Serial.printf("#servo vise %d\n", constrain(q, SERVO_MIN, SERVO_MAX)); }
    return;
  }
  else if (c[0] == 'k') { Serial.printf("#tlm ok=%lu mauvais=%lu\n", tlmOk, tlmBad); }
  else if (c[0] == 'h') {               // h0 / h1 : mode ; hp<ms> : impulsion (<= 500 ms, mode 0) ; hk<a>,<b> : étalonnage
    if (c[1] == 'p') { uint32_t d = min(500L, c.substring(2).toInt()); hMode = 0; hFinImpulsion = millis() + d; hacheur(true); }
    else if (c[1] == 'k') { int i = c.indexOf(','); HA = c.substring(2, i).toFloat(); HB = c.substring(i + 1).toFloat(); }
    else if (c[1] == 'c') {             // hc<V_ON>,<V_OFF>,<V_SECU>,<H_MIN_MS>,<FF_MS>,<FF_DPM>
      float v[6]; int n = 0, a = 2;
      while (n < 6) { int b = c.indexOf(',', a); v[n++] = c.substring(a, b < 0 ? c.length() : b).toFloat(); if (b < 0) break; a = b + 1; }
      if (n == 6) { V_ON = v[0]; V_OFF = v[1]; V_SECU = v[2]; H_MIN_MS = v[3]; FF_MS = v[4]; FF_DPM = v[5]; }
    }
    else if (c[1] == 'm') { MONT_PM = c.substring(2).toInt(); Serial.printf("#montee %d pm/ms\n", MONT_PM); return; }
    else if (c[1] == 'r') { DESC_PM = c.substring(2).toInt(); Serial.printf("#rampe %d pm/ms\n", DESC_PM); return; }
    else if (c[1] == 'x') { capI = 0; capFige = false; capFin = 0; capArme = true; Serial.println("#cap arme"); return; }
    else if (c[1] == 'd') {
      if (!capFige) { Serial.println("#cap vide"); return; }
      for (int k = 0; k < NCAP; k++) { Ech &e = cap[(capI + k) % NCAP]; Serial.printf("#X,%lu,%u,%u,%u\n", e.t, e.mv, e.on, e.g); if (k % 50 == 0) delay(2); }
      Serial.println("#cap fin"); return;
    }
    else if (c[1] == '0' || c[1] == '1') { hMode = c[1] - '0'; hReprise = 0; if (!hMode) hacheur(false); }   // h? : état seul
    uint32_t dt = millis() - tStat;
    Serial.printf("#hacheur mode=%d on=%d V=%.2f HA=%.4f HB=%.3f | ON %.2f OFF %.2f SECU %.2f min %lu ms FF %lu ms/%d | rampes montee %d descente %d pm/ms, max %d | boucle %.1f kHz, trou max %lu us | " VERSION "\n",
      hMode, hOn, vFilt, HA, HB, V_ON, V_OFF, V_SECU, H_MIN_MS, FF_MS, FF_DPM, MONT_PM, DESC_PM, MAX_PM, dt ? nBoucle / (float)dt : 0, gapMax);
    nBoucle = 0; gapMax = 0; tStat = millis();
  }
  else if (c[0] == 'p') { /* ping : garde le chien de garde */ }
}

void setup() {
  pinMode(PIN_HACH, OUTPUT); digitalWrite(PIN_HACH, LOW);
  Serial.begin(115200);
  Serial.setTxTimeoutMs(0);   // 01/11 : sans cela, PC muet = printf bloquant = boucle (et hacheur) figée jusqu'à 1 s
  Serial1.begin(115200, SERIAL_8N1, PIN_TLM, -1);   // réception seule
  Serial2.begin(1000000, SERIAL_8N1, 41, 42);         // pendule : bus du servo
  pinMode(39, INPUT_PULLUP); pinMode(40, INPUT_PULLUP);  // codeur A / B (PCNT x4, 2400 pas/tour, 0 = position au démarrage)
  { pcnt_unit_config_t cu = {}; cu.low_limit = -20000; cu.high_limit = 20000; cu.flags.accum_count = 1; pcnt_new_unit(&cu, &uCod);
    pcnt_glitch_filter_config_t fc = {}; fc.max_glitch_ns = 1000; pcnt_unit_set_glitch_filter(uCod, &fc);
    pcnt_chan_config_t ca = {}; ca.edge_gpio_num = 39; ca.level_gpio_num = 40; pcnt_chan_config_t cb = {}; cb.edge_gpio_num = 40; cb.level_gpio_num = 39;
    pcnt_channel_handle_t a, b; pcnt_new_channel(uCod, &ca, &a); pcnt_new_channel(uCod, &cb, &b);
    pcnt_channel_set_edge_action(a, PCNT_CHANNEL_EDGE_ACTION_DECREASE, PCNT_CHANNEL_EDGE_ACTION_INCREASE);
    pcnt_channel_set_level_action(a, PCNT_CHANNEL_LEVEL_ACTION_KEEP, PCNT_CHANNEL_LEVEL_ACTION_INVERSE);
    pcnt_channel_set_edge_action(b, PCNT_CHANNEL_EDGE_ACTION_INCREASE, PCNT_CHANNEL_EDGE_ACTION_DECREASE);
    pcnt_channel_set_level_action(b, PCNT_CHANNEL_LEVEL_ACTION_KEEP, PCNT_CHANNEL_LEVEL_ACTION_INVERSE);
    pcnt_unit_add_watch_point(uCod, 20000); pcnt_unit_add_watch_point(uCod, -20000);
    pcnt_unit_enable(uCod); pcnt_unit_clear_count(uCod); pcnt_unit_start(uCod); }
  bool okPwm = rmtInit(PIN_ESC, RMT_TX_MODE, RMT_MEM_NUM_BLOCKS_1, 10000000);
  rmtSetEOT(PIN_ESC, LOW);
  xTaskCreatePinnedToCore(tacheDShot, "dshot", 4096, NULL, 2, NULL, 0);
  analogSetPinAttenuation(PIN_VBUS, ADC_11db);
  Wire.begin(1, 14);
  Wire.setClock(400000);
  jaugeOk = nau.begin(&Wire);   // pendule : pas de jauge -> on continue sans
  if (!jaugeOk) Serial.println("#NAU7802 absente (pendule) : poussee non mesuree");
  if (jaugeOk) {
  nau.setLDO(NAU7802_3V0); nau.setGain(NAU7802_GAIN_128); nau.setRate(NAU7802_RATE_80SPS);
  for (int i = 0; i < 10; i++) { while (!nau.available()) delay(1); nau.read(); }
  while (!nau.calibrate(NAU7802_CALMOD_INTERNAL)) delay(100);
  while (!nau.calibrate(NAU7802_CALMOD_OFFSET)) delay(100);
  zero = lire(40);
  }
  Serial.printf("#dshot %d\n", okPwm);
  Serial.println("#" VERSION);
  Serial.println("#pret ms,gaz_pm,g");
}

void lireTelemetrie() {
  // fenêtre glissante de 10 octets : une trame est valide si son CRC8 (KISS) tombe juste
  while (Serial1.available()) {
    uint8_t b = Serial1.read();
    if (tlmN < 10) tlm[tlmN++] = b; else { memmove(tlm, tlm + 1, 9); tlm[9] = b; }
    if (tlmN == 10) {
      if (crc8(tlm, 9) == tlm[9]) {
        tlmOk++;
        float v = ((tlm[1] << 8) | tlm[2]) / 100.0, a = ((tlm[3] << 8) | tlm[4]) / 100.0;
        uint32_t erpm = ((tlm[7] << 8) | tlm[8]) * 100UL;
        Serial.printf("#T,%lu,%lu,%.2f,%.2f,%u\n", millis(), erpm, v, a, tlm[0]);
        tlmN = 0;
      } else tlmBad++;
    }
  }
}

void loop() {
  static uint32_t tEtat = 0;   // pendule : sans jauge, état à 10 Hz (ms, consigne, sortie DShot, bus, hacheur)
  // pendule : état à 20 Hz -> #P,ms,gaz,sortie,bus_V,hacheur,codeur_pas,servo_pos,vit,charge,mA,dV,temp,statut,bouge,erreurs_servo
  static uint32_t tC = 0, tS = 0;
  if (logRapide && micros() - tC >= 2000) { tC += 2000; if (micros() - tC > 20000) tC = micros();
    Serial.printf("#C,%lu,%ld,%d,%.3f,%d\n", micros(), codPas(), gazSortie, vFilt, hOn); }
  if (logRapide && micros() - tS >= 10000) { tS += 10000; if (micros() - tS > 50000) tS = micros(); uint32_t t1 = micros(); sTelemetrie();
    Serial.printf("#S,%lu,%d,%d,%d,%d,%d,%d,%d,%d\n", t1, sv[0], sv[1], sv[2], sv[3], sv[4], sv[5], sv[6], sv[7]); }
  if (!jaugeOk && millis() - tEtat >= 50) { tEtat = millis(); if (!logRapide) sTelemetrie();
    Serial.printf("#P,%lu,%d,%d,%.2f,%d,%ld,%d,%d,%d,%d,%d,%d,%d,%d,%lu\n", millis(), gaz, gazSortie, vFilt, hOn, codPas(),
                  sv[0], sv[1], sv[2], sv[3], sv[4], sv[5], sv[6], sv[7], svErr); }
  lireTelemetrie();
  while (Serial.available()) { char ch = Serial.read(); if (ch == '\n') { traiter(ligne); ligne = ""; } else ligne += ch; }
  if (millis() - dernierOrdre > 500) gaz = 0;               // chien de garde : PC muet -> gaz 0
  {                                                          // 01/11 : lecture à chaque tour de boucle (~10-20 kHz), plus de pas de 1 ms
    uint32_t mv = analogReadMilliVolts(PIN_VBUS);
    adcSom += mv; adcN++; if (mv > adcMax) adcMax = mv;
    vFilt = HA * mv / 1000.0 + HB;                            // brut : bruit ~10 mV, le filtre de 4 ms laissait passer un pic à 14,4 V
    if (hFinImpulsion && (int32_t)(millis() - hFinImpulsion) >= 0) { hFinImpulsion = 0; hacheur(false); }
    uint32_t tu = micros(); if (tBoucle && tu - tBoucle > gapMax) gapMax = tu - tBoucle; tBoucle = tu; nBoucle++;
    int gz = gaz;
    if (gz < gazPrec) {
      tBaisse = millis();
      if (hMode == 1 && FF_MS && gazPrec - gz >= FF_DPM) { hacheur(true); hTenir = millis() + FF_MS; }
    }
    if (capArme && !capFige) {
      cap[capI] = {tu, (uint16_t)mv, (uint8_t)hOn, (uint8_t)(gazSortie / 10)}; capI = (capI + 1) % NCAP;
      if (!capFin && gz < gazPrec - 50) capFin = millis() + 300;
      if (capFin && (int32_t)(millis() - capFin) >= 0) { capFige = true; capArme = false; Serial.println("#cap fige"); }
    }
    gazPrec = gz;
    bool arme = tBaisse && millis() - tBaisse < H_ARME_MS;
    if (hMode == 1) { if ((arme && vFilt >= V_ON) || vFilt >= V_SECU) hacheur(true); else if (vFilt <= V_OFF && millis() - hDebut >= H_MIN_MS && (int32_t)(millis() - hTenir) >= 0) hacheur(false); }
    if (hOn && !hFinImpulsion && millis() - hDebut > H_MAX_MS) { hacheur(false); hMode = 0; hReprise = millis() + 5000; Serial.println("#hacheur coupe : ON trop long, reprise auto dans 5 s"); }
    if (hReprise && (int32_t)(millis() - hReprise) >= 0) { hReprise = 0; hMode = 1; Serial.println("#hacheur reprise mode 1"); }
  }
  static uint32_t tNau = 0;                                  // 01/11 : I2C 1 fois/ms seulement (à chaque tour, la boucle tombait à 1,3 kHz)
  if (micros() - tNau >= 1000 && (tNau = micros(), jaugeOk && nau.available())) {
    long v = nau.read();
    Serial.printf("%lu,%d,%.1f,%lu,%lu\n", millis(), gaz, (v - zero) / K, adcN ? adcSom / adcN : 0, adcMax);
    adcSom = adcN = adcMax = 0;
  }
}
