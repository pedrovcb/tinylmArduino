/* Arduino Uno R3 (ATmega328P) benchmark sketch.
 *
 * Weights stay in PROGMEM and every read goes through pgm_read_*; the serial
 * buffer is the only extra SRAM cost. Only the builtin LED is driven.
 */
#include <tinylm_protocol.h>

static TinylmProtocol protocol(Serial);

void setup()
{
    Serial.begin(115200);
    protocol.reset();          /* clear the line buffer */
    pinMode(LED_BUILTIN, OUTPUT);
    digitalWrite(LED_BUILTIN, LOW);
}

void loop()
{
    protocol.poll();
}
