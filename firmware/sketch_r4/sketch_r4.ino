/* Arduino Uno R4 (RA4M1) benchmark sketch.
 *
 * The model lives in firmware/generated/<model_id>/ and is passed with -I at
 * compile time (scripts/build_and_flash.py). Only the builtin LED and the USB
 * serial are used; no EEPROM/data flash, no watchdog (docs/safety.md).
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
