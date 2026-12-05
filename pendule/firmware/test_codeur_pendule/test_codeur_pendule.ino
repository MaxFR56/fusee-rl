// Test du codeur CICK 38S6G5-600B-G24N (600 impulsions/tour, NPN collecteur ouvert) sur l'ESP32-S3 du banc.
// Câblage de test : rouge -> 5V, noir -> GND, blanc (A) -> GPIO39, vert (B) -> GPIO40 (brochage final du pendule, 12/11),
// 4,7 kΩ de A vers 3V3 et de B vers 3V3 (jamais vers 5 V). GPIO41/42 sont réservées à l'adaptateur du servo sur le pendule.
// Comptage matériel PCNT en quadrature x4 : 2400 pas/tour. Sortie série 115200, 50 Hz : pas, angle (°), vitesse (tr/min).
// Commande « z » : remise à zéro.
#include "driver/pulse_cnt.h"
#define PIN_A 39
#define PIN_B 40
const int PAS_TOUR = 2400;
pcnt_unit_handle_t unite = NULL;
volatile int64_t tours = 0;   // débordements du compteur 16 bits (limites ±20000)
static bool IRAM_ATTR surDebord(pcnt_unit_handle_t u, const pcnt_watch_event_data_t *e, void *) {
  tours += e->watch_point_value; return false;
}
int64_t lirePas() { int c = 0; pcnt_unit_get_count(unite, &c); return tours + c; }

void setup() {
  Serial.begin(115200);
  Serial.setTxTimeoutMs(0);
  pinMode(PIN_A, INPUT_PULLUP); pinMode(PIN_B, INPUT_PULLUP);   // tirages internes en plus des 4,7 kΩ
  pcnt_unit_config_t cu = {}; cu.low_limit = -20000; cu.high_limit = 20000; cu.flags.accum_count = 1;
  pcnt_new_unit(&cu, &unite);
  pcnt_glitch_filter_config_t fc = {}; fc.max_glitch_ns = 1000; pcnt_unit_set_glitch_filter(unite, &fc);
  pcnt_chan_config_t ca = {}; ca.edge_gpio_num = PIN_A; ca.level_gpio_num = PIN_B;
  pcnt_chan_config_t cb = {}; cb.edge_gpio_num = PIN_B; cb.level_gpio_num = PIN_A;
  pcnt_channel_handle_t chA, chB; pcnt_new_channel(unite, &ca, &chA); pcnt_new_channel(unite, &cb, &chB);
  pcnt_channel_set_edge_action(chA, PCNT_CHANNEL_EDGE_ACTION_DECREASE, PCNT_CHANNEL_EDGE_ACTION_INCREASE);
  pcnt_channel_set_level_action(chA, PCNT_CHANNEL_LEVEL_ACTION_KEEP, PCNT_CHANNEL_LEVEL_ACTION_INVERSE);
  pcnt_channel_set_edge_action(chB, PCNT_CHANNEL_EDGE_ACTION_INCREASE, PCNT_CHANNEL_EDGE_ACTION_DECREASE);
  pcnt_channel_set_level_action(chB, PCNT_CHANNEL_LEVEL_ACTION_KEEP, PCNT_CHANNEL_LEVEL_ACTION_INVERSE);
  pcnt_unit_add_watch_point(unite, 20000); pcnt_unit_add_watch_point(unite, -20000);
  pcnt_event_callbacks_t cbs = {}; cbs.on_reach = surDebord; pcnt_unit_register_event_callbacks(unite, &cbs, NULL);
  pcnt_unit_enable(unite); pcnt_unit_clear_count(unite); pcnt_unit_start(unite);
  Serial.println("#codeur pret : pas,angle_deg,tr_min,A,B");
}

void loop() {
  static int64_t prec = 0; static uint32_t t = 0;
  while (Serial.available()) if (Serial.read() == 'z') { pcnt_unit_clear_count(unite); tours = 0; prec = 0; }
  if (millis() - t >= 20) {   // 50 Hz (affichage en direct)
    t = millis();
    int64_t p = lirePas();
    Serial.printf("%lld,%.2f,%.1f,%d,%d\n", p, p * 360.0 / PAS_TOUR, (p - prec) * 3000.0 / PAS_TOUR, digitalRead(PIN_A), digitalRead(PIN_B));
    prec = p;
  }
}
