/*
 * Instrumentacion dinamica de QEMU para las pruebas GEMM RISC-V.
 * Cuenta instrucciones del programa invitado, operaciones RVV relevantes
 * y eventos de lectura/escritura instrumentados por QEMU.
 * Incluye codigo de arranque y bibliotecas; NO mide ciclos ni cache misses.
 * Compilar en el equipo ANFITRION (gcc nativo), no con GCC RISC-V.
 */
#include <qemu-plugin.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

QEMU_PLUGIN_EXPORT int qemu_plugin_version = QEMU_PLUGIN_VERSION;

enum { TOTAL, VSET, VLOAD, VSTORE, VFMACC, NUM_COUNTERS };
static uint64_t counts[NUM_COUNTERS];
static uint64_t mem_reads, mem_writes;

static void instruction_executed(unsigned int vcpu, void *userdata)
{
    (void)vcpu;
    uintptr_t kind = (uintptr_t)userdata;
    __atomic_fetch_add(&counts[TOTAL], 1, __ATOMIC_RELAXED);
    if (kind != TOTAL && kind < NUM_COUNTERS) {
        __atomic_fetch_add(&counts[kind], 1, __ATOMIC_RELAXED);
    }
}

static void memory_accessed(unsigned int vcpu, qemu_plugin_meminfo_t info,
                            uint64_t vaddr, void *userdata)
{
    (void)vcpu;
    (void)vaddr;
    (void)userdata;
    uint64_t *counter = qemu_plugin_mem_is_store(info) ? &mem_writes : &mem_reads;
    __atomic_fetch_add(counter, 1, __ATOMIC_RELAXED);
}

static void translated_block(struct qemu_plugin_tb *tb, void *userdata)
{
    (void)userdata;
    size_t n = qemu_plugin_tb_n_insns(tb);
    for (size_t i = 0; i < n; i++) {
        struct qemu_plugin_insn *insn = qemu_plugin_tb_get_insn(tb, i);
        char *disas = qemu_plugin_insn_disas(insn);
        uintptr_t kind = TOTAL;
        if (disas) {
            if (strstr(disas, "vsetvl")) kind = VSET;
            else if (strstr(disas, "vle32.v")) kind = VLOAD;
            else if (strstr(disas, "vse32.v")) kind = VSTORE;
            else if (strstr(disas, "vfmacc.")) kind = VFMACC;
            g_free(disas);
        }
        qemu_plugin_register_vcpu_insn_exec_cb(
            insn, instruction_executed, QEMU_PLUGIN_CB_NO_REGS,
            (void *)kind);
        qemu_plugin_register_vcpu_mem_cb(
            insn, memory_accessed, QEMU_PLUGIN_CB_NO_REGS,
            QEMU_PLUGIN_MEM_RW, NULL);
    }
}

static void report(void *userdata)
{
    (void)userdata;
    char msg[1024];
    snprintf(msg, sizeof(msg),
        "\n=== CONTEO DINAMICO QEMU ===\n"
        "Instrucciones invitadas totales: %llu\n"
        "RVV vsetvl*:                 %llu\n"
        "RVV vle32.v:                %llu\n"
        "RVV vse32.v:                %llu\n"
        "RVV vfmacc.*:               %llu\n"
        "Eventos lectura memoria:   %llu\n"
        "Eventos escritura memoria: %llu\n"
        "Incluye arranque/bibliotecas. No equivale a ciclos ni trafico DRAM.\n"
        "============================\n",
        (unsigned long long)counts[TOTAL],
        (unsigned long long)counts[VSET],
        (unsigned long long)counts[VLOAD],
        (unsigned long long)counts[VSTORE],
        (unsigned long long)counts[VFMACC],
        (unsigned long long)mem_reads,
        (unsigned long long)mem_writes);
    qemu_plugin_outs(msg);
}

QEMU_PLUGIN_EXPORT int qemu_plugin_install(qemu_plugin_id_t id,
                                            const qemu_info_t *info,
                                            int argc, char **argv)
{
    (void)info;
    (void)argc;
    (void)argv;
    qemu_plugin_register_vcpu_tb_trans_cb(id, translated_block, NULL);
    qemu_plugin_register_atexit_cb(id, report, NULL);
    return 0;
}
