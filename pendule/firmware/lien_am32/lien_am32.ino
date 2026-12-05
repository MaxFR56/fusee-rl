// Lien PC ↔ chargeur d'amorçage AM32 de l'ESC (14/11) : lecture seule de l'EEPROM des réglages.
// Le fil signal de l'ESC (GPIO21, celui du DShot) est tenu HAUT : à la mise sous tension, le chargeur AM32
// voit la ligne haute et reste en mode série (19200 bauds, 8N1, un seul fil, demi-duplex) au lieu de lancer le moteur.
// GPIO47 (TRIG du hacheur) tenu à 0. Ordres (USB, une ligne) :
//   H : ligne tenue haute (sortie)      ?  : état
//   X<hex> : envoie les octets, puis écoute la réponse (premier octet sous 20 ms, fin après 10 bits de silence) -> R<hex>
#include "soc/gpio_reg.h"
#include "driver/gpio.h"
#include "esp_cpu.h"
#define PIN_ESC 21
#define PIN_HACHEUR 47
static const uint32_t M = 1UL << PIN_ESC;
static uint32_t CYC_BIT;                       // cycles CPU par bit à 19200 bauds
static portMUX_TYPE mux = portMUX_INITIALIZER_UNLOCKED;

static inline void sortie() { REG_WRITE(GPIO_ENABLE_W1TS_REG, M); }
static inline void entree() { REG_WRITE(GPIO_ENABLE_W1TC_REG, M); }
static inline void haut() { REG_WRITE(GPIO_OUT_W1TS_REG, M); }
static inline void bas() { REG_WRITE(GPIO_OUT_W1TC_REG, M); }
static inline int lire() { return (REG_READ(GPIO_IN_REG) & M) ? 1 : 0; }
static inline void attendre(uint32_t t0, uint32_t n) { while ((uint32_t)(esp_cpu_get_cycle_count() - t0) < n) {} }

void envoyer(const uint8_t *b, int n) {
  haut(); sortie(); delayMicroseconds(200);
  for (int k = 0; k < n; k++) {
    portENTER_CRITICAL(&mux);
    uint32_t t0 = esp_cpu_get_cycle_count();
    bas(); attendre(t0, CYC_BIT);
    for (int i = 0; i < 8; i++) { if (b[k] >> i & 1) haut(); else bas(); attendre(t0, CYC_BIT * (2 + i)); }
    haut(); attendre(t0, CYC_BIT * 10);
    portEXIT_CRITICAL(&mux);
  }
  entree();                                    // on relâche : l'ESC répond sur le même fil (tirage haut)
}

int recevoir(uint8_t *b, int nmax) {            // tout en section critique (≤ ~80 ms : réponses de ≤ 70 octets)
  int n = 0;
  portENTER_CRITICAL(&mux);
  uint32_t lim = CYC_BIT * 400;                   // ~20 ms pour le premier octet
  while (n < nmax) {
    uint32_t t0 = esp_cpu_get_cycle_count(); bool depart = false;
    while ((uint32_t)(esp_cpu_get_cycle_count() - t0) < lim) { if (!lire()) { depart = true; break; } }
    if (!depart) break;
    uint32_t t1 = esp_cpu_get_cycle_count(); int v = 0;
    for (int i = 0; i < 8; i++) { attendre(t1, CYC_BIT * (i + 1) + CYC_BIT / 2); v |= lire() << i; }
    attendre(t1, CYC_BIT * 9 + CYC_BIT / 2);      // milieu du bit d'arrêt
    b[n++] = v;
    lim = CYC_BIT * 10;                           // fin du message : 10 bits de silence
  }
  portEXIT_CRITICAL(&mux);
  return n;
}

String ligne;
void setup() {
  gpio_reset_pin((gpio_num_t)PIN_HACHEUR); pinMode(PIN_HACHEUR, OUTPUT); digitalWrite(PIN_HACHEUR, LOW);
  gpio_reset_pin((gpio_num_t)PIN_ESC);
  gpio_set_direction((gpio_num_t)PIN_ESC, GPIO_MODE_INPUT_OUTPUT);
  gpio_pullup_en((gpio_num_t)PIN_ESC);
  haut(); sortie();
  CYC_BIT = (uint32_t)(getCpuFrequencyMhz() * 1000000UL / 19200UL);
  Serial.begin(115200);
}

void loop() {
  while (Serial.available()) {
    char ch = Serial.read();
    if (ch != '\n') { ligne += ch; continue; }
    ligne.trim();
    if (ligne == "H") { haut(); sortie(); Serial.println("#haut"); }
    else if (ligne == "?") Serial.printf("#lien_am32 ligne=%d sortie=%d cpu=%lu MHz\n", lire(), (REG_READ(GPIO_ENABLE_REG) & M) ? 1 : 0, getCpuFrequencyMhz());
    else if (ligne.length() > 1 && ligne[0] == 'X') {
      static uint8_t tx[300], rx[300]; int n = 0;
      for (int i = 1; i + 1 < (int)ligne.length() && n < 300; i += 2) tx[n++] = strtol(ligne.substring(i, i + 2).c_str(), nullptr, 16);
      envoyer(tx, n);
      int m = recevoir(rx, 300);
      Serial.print("R"); for (int i = 0; i < m; i++) Serial.printf("%02X", rx[i]); Serial.println();
    }
    ligne = "";
  }
}
