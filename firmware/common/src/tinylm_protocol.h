/* Shared serial protocol for the Arduino sketches (bench/serial_protocol.md).
 *
 * Host -> device:  Q <id> <id> ... | PING | INFO | MEM | RESET
 * Device -> host:  A <tokens> | t_us=N | tok_us=N | peak_stack=N
 *
 * Kept header-only and C++ so both sketches (R3 and R4) use exactly the same
 * implementation.
 */
#ifndef TINYLM_PROTOCOL_H
#define TINYLM_PROTOCOL_H

#include <Arduino.h>
#include <string.h>

#include "model_config.h"
#include "tinylm_infer.h"

#if defined(__AVR__)
/* Provided by avr-libc: first byte of the heap, used for the free-RAM probe. */
extern "C" char __heap_start;
#endif

class TinylmProtocol {
public:
    explicit TinylmProtocol(Stream &serial) : serial_(serial) {}

    /* The sketch owns the port setup: `Serial.begin(115200)` differs between the
     * AVR UART and the Renesas USB CDC, so the protocol only deals with Stream. */
    void reset()
    {
        len_ = 0;
    }

    void poll()
    {
        while (serial_.available() > 0) {
            char c = (char)serial_.read();
            if (c == '\n' || c == '\r') {
                if (len_ > 0) {
                    line_[len_] = '\0';
                    handle(line_);
                    len_ = 0;
                }
            } else if (len_ < sizeof(line_) - 1) {
                line_[len_++] = c;
            } else {
                len_ = 0;
                serial_.print(F("E overflow\n"));
            }
        }
    }

private:
    Stream &serial_;
    char line_[160];
    uint8_t len_ = 0;

    void handle(const char *line)
    {
        if (strncmp(line, "PING", 4) == 0) {
            serial_.print(F("OK pong\n"));
        } else if (strncmp(line, "INFO", 4) == 0) {
            serial_.print(F("INFO id="));
            serial_.print(tl_model_id());
            serial_.print(F(" bits="));
            serial_.print(TINYLM_BITS);
            serial_.print(F(" vocab="));
            serial_.print(TINYLM_VOCAB);
            serial_.print(F(" d_model="));
            serial_.print(TINYLM_D_MODEL);
            serial_.print(F(" ctx="));
            serial_.print(TINYLM_CTX);
            serial_.print(F(" sram="));
            serial_.println(tl_sram_bytes());
        } else if (strncmp(line, "MEM", 3) == 0) {
            serial_.print(F("MEM sram_model="));
            serial_.print(tl_sram_bytes());
            serial_.print(F(" free_ram="));
            serial_.println(free_ram());
        } else if (strncmp(line, "RESET", 5) == 0) {
            sample_stack();
            serial_.print(F("OK reset\n"));
        } else if (line[0] == 'Q') {
            run(line + 1);
        } else {
            serial_.print(F("E bad_command\n"));
        }
    }

    void run(const char *arguments)
    {
        uint8_t ids[TINYLM_CTX];
        uint8_t count = 0;
        const char *cursor = arguments;
        while (count < TINYLM_CTX) {
            while (*cursor == ' ') {
                cursor++;
            }
            if (*cursor < '0' || *cursor > '9') {
                break;
            }
            int value = 0;
            while (*cursor >= '0' && *cursor <= '9') {
                value = value * 10 + (*cursor - '0');
                cursor++;
            }
            if (value < 0 || value >= TINYLM_VOCAB) {
                serial_.print(F("E token_out_of_range\n"));
                return;
            }
            ids[count++] = (uint8_t)value;
        }
        if (count == 0) {
            serial_.print(F("E empty_query\n"));
            return;
        }
        uint8_t out[TINYLM_MAX_STEPS];
        unsigned long start = micros();
        uint8_t produced = tl_generate(ids, count, out, TINYLM_MAX_STEPS);
        unsigned long elapsed = micros() - start;
        sample_stack();
        serial_.print(F("A"));
        for (uint8_t i = 0; i < produced; i++) {
            serial_.print(' ');
            serial_.print((unsigned)out[i]);
        }
        serial_.print(F(" | t_us="));
        serial_.print(elapsed);
        serial_.print(F(" | tok_us="));
        serial_.print(produced > 0 ? elapsed / produced : elapsed);
        serial_.print(F(" | peak_stack="));
        serial_.print(peak_stack());
        serial_.print('\n');
    }

    /* Stack high-water mark. On AVR the stack pointer is readable, so the
     * firmware samples it after every command; on ARM we report 0, which the
     * benchmark records as "not measured" instead of inventing a number. */
    void sample_stack()
    {
#if defined(__AVR__)
        uint16_t sp = SP;
        if (sp < stack_min_ || stack_min_ == 0) {
            stack_min_ = sp;
        }
#endif
    }

    uint16_t peak_stack() const
    {
#if defined(__AVR__)
        if (stack_min_ == 0) {
            return 0;
        }
        return (uint16_t)((uint16_t)&__heap_start - stack_min_);
#else
        return 0;
#endif
    }

    uint16_t free_ram() const
    {
#if defined(__AVR__)
        return (uint16_t)((uint16_t)SP - (uint16_t)&__heap_start);
#else
        return 0;
#endif
    }

#if defined(__AVR__)
    uint16_t stack_min_ = 0;
#endif
};

#endif /* TINYLM_PROTOCOL_H */
