#ifndef DFM_NIF_SINGLE_TU
#error "Include only from c_src/dfm_nif.c"
#endif

/* ---------------- CPU Kernel Loading & Unified Invocation ---------------- */

static ERL_NIF_TERM nif_load_kernel(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 3) return enif_make_badarg(env);
    ErlNifBinary path_bin, sym_bin;
    if (!enif_inspect_binary(env, argv[0], &path_bin) ||
        !enif_inspect_binary(env, argv[1], &sym_bin) ||
        path_bin.size == 0 || sym_bin.size == 0) {
        return enif_make_badarg(env);
    }

    DfmKernelAbi abi_kind;
    if (enif_is_identical(argv[2], g_atoms.raw)) {
        abi_kind = DFM_ABI_RAW;
    } else if (enif_is_identical(argv[2], g_atoms.entry)) {
        abi_kind = DFM_ABI_ENTRY;
    } else if (enif_is_identical(argv[2], g_atoms.range)) {
        abi_kind = DFM_ABI_RANGE;
    } else {
        return enif_make_badarg(env);
    }

    int bad_path = 0, bad_sym = 0;
    char *path = bin_to_cstr(&path_bin, &bad_path);
    char *sym = bin_to_cstr(&sym_bin, &bad_sym);
    if (!path || !sym) {
        free(path);
        free(sym);
        return (bad_path || bad_sym) ? enif_make_badarg(env) : make_error_binary(env, "out of memory");
    }

    void *handle = NULL;
    void *fn_ptr = NULL;
    ERL_NIF_TERM err_term;
    if (!dlopen_checked_kernel(env, path, sym, &handle, &fn_ptr, &err_term)) {
        free(path);
        free(sym);
        return err_term;
    }
    free(path);
    free(sym);

    DfmKernel *k = (DfmKernel *)enif_alloc_resource(DFM_KERNEL_TYPE, sizeof(DfmKernel));
    if (!k) return make_error_binary(env, "out of memory");
    k->fn_ptr = fn_ptr;
    k->abi_kind = abi_kind;

    ERL_NIF_TERM term = enif_make_resource(env, k);
    enif_release_resource(k);
    return enif_make_tuple2(env, g_atoms.ok, term);
}

typedef struct {
    DfmCpuPool *pool;
    int64_t worker_id;
    uint64_t initial_epoch;
#if defined(__linux__)
    uint64_t initial_aff_gen;
#endif
} DfmPoolWorkerInit;

static void run_range_job_stealing(DfmRangeJob *job) {
    int64_t total = job->total_items;
    int64_t chunk = job->chunk_size;
    if (job->cb_fn != NULL) {
        dfm_par_cb_fn cb = job->cb_fn;
        int64_t *arg = job->cb_arg;
        for (;;) {
            uint64_t s_u = atomic_fetch_add_explicit(&job->next_pos, (uint64_t)chunk, memory_order_relaxed);
            if (s_u >= (uint64_t)total) {
                break;
            }
            int64_t s = (int64_t)s_u;
            int64_t e = (total - s > chunk) ? (s + chunk) : total;
            cb(s, e, arg);
        }
        return;
    }
    for (;;) {
        if (atomic_load_explicit(&job->err_rc, memory_order_relaxed) != 0) {
            break;
        }
        uint64_t s_u = atomic_fetch_add_explicit(&job->next_pos, (uint64_t)chunk, memory_order_relaxed);
        if (s_u >= (uint64_t)total) {
            break;
        }
        int64_t s = (int64_t)s_u;
        int64_t e = (total - s > chunk) ? (s + chunk) : total;
        int32_t rc = job->fn(
            job->inputs, job->outputs, s, e, job->cpu_ctx_addr, job->dims, job->num_dims
        );
        if (rc != 0) {
            int32_t expected = 0;
            atomic_compare_exchange_strong_explicit(
                &job->err_rc, &expected, rc, memory_order_release, memory_order_relaxed
            );
            break;
        }
    }
}

static void *local_range_worker_entry(void *arg) {
#if defined(__APPLE__)
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
    run_range_job_stealing((DfmRangeJob *)arg);
    return NULL;
}

static void *cpu_pool_worker_entry(void *arg) {
    DfmPoolWorkerInit *init = (DfmPoolWorkerInit *)arg;
    DfmCpuPool *pool = init->pool;
    int64_t my_id = init->worker_id;
    uint64_t seen_epoch = init->initial_epoch;
#if defined(__linux__)
    uint64_t seen_aff_gen = init->initial_aff_gen;
#endif
    free(init);

#if defined(__APPLE__)
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif

    for (;;) {
        uint64_t st = atomic_load_explicit(&pool->state, memory_order_acquire);
        uint64_t st_epoch = st >> 16;
        int64_t st_active = (int64_t)(st & 0xFFFFu);
        if (st_epoch == seen_epoch || my_id > st_active) {
            if (st_epoch != seen_epoch) {
                seen_epoch = st_epoch;
            }
            for (int sp = 0; sp < DFM_POOL_SPIN_ITERS; sp++) {
                dfm_cpu_pause();
                st = atomic_load_explicit(&pool->state, memory_order_acquire);
                st_epoch = st >> 16;
                st_active = (int64_t)(st & 0xFFFFu);
                if (st_epoch != seen_epoch) {
                    if (my_id <= st_active) {
                        break;
                    }
                    seen_epoch = st_epoch;
                }
            }
        }
        if (st_epoch == seen_epoch || my_id > st_active) {
            pthread_mutex_lock(&pool->wake_lock);
            int low_slot = (my_id >= 1 && my_id <= DFM_POOL_WAKE_SLOTS);
            uint64_t my_bit = low_slot ? (1ULL << (unsigned)(my_id - 1)) : 0ULL;
            if (low_slot) {
                atomic_fetch_or_explicit(&pool->sleeping_mask, my_bit, memory_order_seq_cst);
            } else {
                atomic_fetch_add_explicit(&pool->sleeping_high, 1, memory_order_seq_cst);
            }
            for (;;) {
                st = atomic_load_explicit(&pool->state, memory_order_seq_cst);
                st_epoch = st >> 16;
                st_active = (int64_t)(st & 0xFFFFu);
                if (st_epoch != seen_epoch) {
                    if (my_id <= st_active) {
                        break;
                    }
                    seen_epoch = st_epoch;
                }
                pthread_cond_wait(
                    low_slot ? &pool->wake_conds[my_id - 1] : &pool->wake_cond_high,
                    &pool->wake_lock
                );
            }
            if (low_slot) {
                atomic_fetch_and_explicit(&pool->sleeping_mask, ~my_bit, memory_order_seq_cst);
            } else {
                atomic_fetch_sub_explicit(&pool->sleeping_high, 1, memory_order_seq_cst);
            }
            pthread_mutex_unlock(&pool->wake_lock);
        }
        seen_epoch = st_epoch;
        DfmRangeJob *job = pool->job;

#if defined(__linux__)
        if (atomic_load_explicit(&pool->affinity_gen_atomic, memory_order_acquire) != seen_aff_gen) {
            int apply_aff = 0;
            uint8_t aff_stack[256];
            uint8_t *aff_copy = NULL;
            size_t aff_copy_len = 0;
            cpu_set_t restore_stack;
            cpu_set_t *restore_set = NULL;
            size_t restore_sz = 0;
            pthread_mutex_lock(&pool->wake_lock);
            if (seen_aff_gen != pool->affinity_gen) {
                if (pool->affinity_bytes != NULL && pool->affinity_len > 0) {
                    aff_copy_len = pool->affinity_len;
                    aff_copy = (aff_copy_len <= sizeof(aff_stack))
                        ? aff_stack
                        : (uint8_t *)malloc(aff_copy_len);
                    if (aff_copy != NULL) {
                        memcpy(aff_copy, pool->affinity_bytes, aff_copy_len);
                        apply_aff = 1;
                        seen_aff_gen = pool->affinity_gen;
                    }
                } else if (pool->default_set != NULL && pool->default_set_size > 0) {
                    restore_sz = pool->default_set_size;
                    restore_set = (restore_sz <= sizeof(restore_stack))
                        ? &restore_stack
                        : (cpu_set_t *)malloc(restore_sz);
                    if (restore_set != NULL) {
                        memcpy(restore_set, pool->default_set, restore_sz);
                        apply_aff = 2;
                        seen_aff_gen = pool->affinity_gen;
                    }
                } else {
                    seen_aff_gen = pool->affinity_gen;
                }
            }
            pthread_mutex_unlock(&pool->wake_lock);

            if (apply_aff == 1) {
                dfm_apply_cpuset_bytes_self(aff_copy, aff_copy_len);
                if (aff_copy != aff_stack) free(aff_copy);
            } else if (apply_aff == 2) {
                (void)pthread_setaffinity_np(pthread_self(), restore_sz, restore_set);
                if (restore_set != &restore_stack) free(restore_set);
            }
        }
#endif

        run_range_job_stealing(job);

        int64_t done = atomic_fetch_add_explicit(&pool->done_workers, 1, memory_order_seq_cst) + 1;
        if (done == st_active &&
            atomic_load_explicit(&pool->caller_sleeping, memory_order_seq_cst) != 0) {
            pthread_mutex_lock(&pool->wake_lock);
            pthread_cond_signal(&pool->done_cond);
            pthread_mutex_unlock(&pool->wake_lock);
        }
    }
    return NULL;
}

static int run_range_local_stealing(DfmRangeJob *job, int64_t nthreads) {
    pthread_t threads_stack[DFM_STACK_THREADS_CAP];
    unsigned char spawned_stack[DFM_STACK_THREADS_CAP];
    pthread_t *threads = (nthreads <= DFM_STACK_THREADS_CAP)
        ? threads_stack
        : (pthread_t *)malloc((size_t)nthreads * sizeof(pthread_t));
    unsigned char *spawned_flags = (nthreads <= DFM_STACK_THREADS_CAP)
        ? spawned_stack
        : (unsigned char *)calloc((size_t)nthreads, sizeof(unsigned char));

    if (!threads || !spawned_flags) {
        if (threads != threads_stack) free(threads);
        if (spawned_flags != spawned_stack) free(spawned_flags);
        return -1;
    }
    if (spawned_flags == spawned_stack) {
        memset(spawned_stack, 0, (size_t)nthreads);
    }

    pthread_attr_t attr;
    int have_attr = 0;
    if (pthread_attr_init(&attr) == 0) {
        if (pthread_attr_setstacksize(&attr, dfm_effective_stack_size(DFM_WORKER_STACK_BYTES)) == 0) {
            have_attr = 1;
        } else {
            pthread_attr_destroy(&attr);
        }
    }
    if (have_attr) {
        for (int64_t t = 1; t < nthreads; t++) {
            if (pthread_create(&threads[t], &attr, local_range_worker_entry, job) == 0) {
                spawned_flags[t] = 1;
            }
        }
        pthread_attr_destroy(&attr);
    }

    run_range_job_stealing(job);

    for (int64_t t = 1; t < nthreads; t++) {
        if (spawned_flags[t]) {
            pthread_join(threads[t], NULL);
        }
    }
    if (threads != threads_stack) free(threads);
    if (spawned_flags != spawned_stack) free(spawned_flags);
    return 0;
}

static int dispatch_range_job(
    DfmRangeJob *job,
    int64_t nthreads,
    long online_cpus,
    const uint8_t *aff_bytes,
    size_t aff_len
#if defined(__linux__)
    ,
    const DfmSavedAffinity *saved_aff
#endif
) {
    DfmRtState *rt = get_rt();
    DfmCpuPool *pool = &rt->cpu_pool;
    int64_t want_workers = nthreads - 1;
    int64_t pool_cap = (online_cpus > 1)
        ? ((int64_t)online_cpus - 1)
        : ((online_cpus == 1) ? 1 : 63);
    if (pool_cap > 65535) pool_cap = 65535;
    if (want_workers > pool_cap) want_workers = pool_cap;

#if !defined(__linux__)
    (void)aff_bytes;
    (void)aff_len;
#endif

    /*
     * Use the persistent detached pool only when the NIF image is pinned (RTLD_NODELETE)
     * and the pool is idle; concurrent callers fall back to joinable dynamic work-stealing.
     */
    if (g_dfm_priv.pinned && want_workers > 0 && pthread_mutex_trylock(&pool->busy_lock) == 0) {
        int need_setup = (pool->spawned_workers < want_workers);
#if defined(__linux__)
        int caller_pinned = (saved_aff != NULL && saved_aff->active);
        int aff_changed = 0;
        if (aff_len == 0 || caller_pinned) {
            if (pool->default_set == NULL && caller_pinned && saved_aff->orig_set != NULL &&
                saved_aff->orig_size > 0) {
                need_setup = 1;
            }
            aff_changed = (pool->affinity_len != aff_len) ||
                (aff_len > 0 && (pool->affinity_bytes == NULL ||
                                 memcmp(pool->affinity_bytes, aff_bytes, aff_len) != 0));
            if (aff_changed) {
                need_setup = 1;
            }
        }
#endif
        if (need_setup) {
            pthread_mutex_lock(&pool->wake_lock);
#if defined(__linux__)
            if (aff_len == 0 || caller_pinned) {
                if (pool->default_set == NULL && caller_pinned && saved_aff->orig_set != NULL &&
                    saved_aff->orig_size > 0) {
                    cpu_set_t *def = (cpu_set_t *)malloc(saved_aff->orig_size);
                    if (def != NULL) {
                        memcpy(def, saved_aff->orig_set, saved_aff->orig_size);
                        pool->default_set = def;
                        pool->default_set_size = saved_aff->orig_size;
                    }
                }
                if (aff_changed) {
                    if (aff_len > 0) {
                        uint8_t *next_buf = (uint8_t *)malloc(aff_len);
                        if (next_buf == NULL) {
                            pthread_mutex_unlock(&pool->wake_lock);
                            pthread_mutex_unlock(&pool->busy_lock);
                            return run_range_local_stealing(job, nthreads);
                        }
                        memcpy(next_buf, aff_bytes, aff_len);
                        free(pool->affinity_bytes);
                        pool->affinity_bytes = next_buf;
                        pool->affinity_len = aff_len;
                        pool->affinity_gen++;
                        atomic_store_explicit(&pool->affinity_gen_atomic, pool->affinity_gen, memory_order_release);
                    } else {
                        free(pool->affinity_bytes);
                        pool->affinity_bytes = NULL;
                        pool->affinity_len = 0;
                        pool->affinity_gen++;
                        atomic_store_explicit(&pool->affinity_gen_atomic, pool->affinity_gen, memory_order_release);
                    }
                }
            }
#endif
            if (!pool->wake_conds_init) {
                for (int i = 0; i < DFM_POOL_WAKE_SLOTS; i++) {
                    pthread_cond_init(&pool->wake_conds[i], NULL);
                }
                pool->wake_conds_init = 1;
            }
            if (pool->spawned_workers < want_workers) {
                pthread_attr_t attr;
                int have_attr = 0;
                if (pthread_attr_init(&attr) == 0) {
                    if (pthread_attr_setstacksize(&attr, dfm_effective_stack_size(DFM_WORKER_STACK_BYTES)) == 0 &&
                        pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED) == 0) {
                        have_attr = 1;
                    } else {
                        pthread_attr_destroy(&attr);
                    }
                }
                while (pool->spawned_workers < want_workers) {
                    DfmPoolWorkerInit *init = (DfmPoolWorkerInit *)malloc(sizeof(DfmPoolWorkerInit));
                    if (!init) break;
                    int64_t next_id = pool->spawned_workers + 1;
                    init->pool = pool;
                    init->worker_id = next_id;
                    init->initial_epoch = pool->epoch;
#if defined(__linux__)
                    init->initial_aff_gen = pool->affinity_gen;
#endif
                    pthread_t tid;
                    if (have_attr &&
                        pthread_create(&tid, &attr, cpu_pool_worker_entry, init) == 0) {
                        pool->spawned_workers = next_id;
                    } else {
                        free(init);
                        break;
                    }
                }
                if (have_attr) {
                    pthread_attr_destroy(&attr);
                }
            }
            pthread_mutex_unlock(&pool->wake_lock);
        }

        int64_t active = (pool->spawned_workers < want_workers) ? pool->spawned_workers : want_workers;
        if (active > 0) {
            pool->job = job;
            atomic_store_explicit(&pool->done_workers, 0, memory_order_relaxed);
            atomic_store_explicit(&pool->caller_sleeping, 0, memory_order_relaxed);
            uint64_t next_epoch = (pool->epoch + 1u) & 0xFFFFFFFFFFFFULL;
            pool->epoch = next_epoch;
            uint64_t next_state = (next_epoch << 16) | (uint64_t)active;
            atomic_store_explicit(&pool->state, next_state, memory_order_seq_cst);

            uint64_t active_mask = (active >= DFM_POOL_WAKE_SLOTS)
                ? ~0ULL
                : ((1ULL << (unsigned)active) - 1ULL);
            uint64_t sm = atomic_load_explicit(&pool->sleeping_mask, memory_order_seq_cst) & active_mask;
            int64_t sh = (active > DFM_POOL_WAKE_SLOTS)
                ? atomic_load_explicit(&pool->sleeping_high, memory_order_seq_cst)
                : 0;
            if (sm != 0ULL || sh > 0) {
                pthread_mutex_lock(&pool->wake_lock);
                sm = atomic_load_explicit(&pool->sleeping_mask, memory_order_relaxed) & active_mask;
                while (sm != 0ULL) {
                    int bit = __builtin_ctzll(sm);
                    pthread_cond_signal(&pool->wake_conds[bit]);
                    sm &= sm - 1ULL;
                }
                if (active > DFM_POOL_WAKE_SLOTS &&
                    atomic_load_explicit(&pool->sleeping_high, memory_order_relaxed) > 0) {
                    pthread_cond_broadcast(&pool->wake_cond_high);
                }
                pthread_mutex_unlock(&pool->wake_lock);
            }

            run_range_job_stealing(job);

            if (atomic_load_explicit(&pool->done_workers, memory_order_acquire) < active) {
                for (int sp = 0; sp < DFM_POOL_SPIN_ITERS; sp++) {
                    dfm_cpu_pause();
                    if (atomic_load_explicit(&pool->done_workers, memory_order_acquire) >= active) {
                        break;
                    }
                }
            }
            if (atomic_load_explicit(&pool->done_workers, memory_order_acquire) < active) {
                pthread_mutex_lock(&pool->wake_lock);
                atomic_store_explicit(&pool->caller_sleeping, 1, memory_order_seq_cst);
                while (atomic_load_explicit(&pool->done_workers, memory_order_seq_cst) < active) {
                    pthread_cond_wait(&pool->done_cond, &pool->wake_lock);
                }
                atomic_store_explicit(&pool->caller_sleeping, 0, memory_order_relaxed);
                pthread_mutex_unlock(&pool->wake_lock);
            }
            pool->job = NULL;
        } else {
            run_range_job_stealing(job);
        }
        pthread_mutex_unlock(&pool->busy_lock);
        return 0;
    }

    return run_range_local_stealing(job, nthreads);
}

typedef struct {
    long online_cpus;
    const uint8_t *aff_bytes;
    size_t aff_len;
#if defined(__linux__)
    const DfmSavedAffinity *saved_aff;
#endif
} DfmParExecCtx;

static void dfm_cpu_par_range(
    int64_t exec_ctx_addr,
    int64_t total_items,
    int64_t chunk_size,
    int64_t nthreads,
    int64_t cb_fn_addr,
    int64_t *cb_arg
) {
    if (total_items <= 0 || cb_fn_addr == 0) return;
    dfm_par_cb_fn cb = (dfm_par_cb_fn)(uintptr_t)cb_fn_addr;
    if (chunk_size < 1) chunk_size = 1;
    if (nthreads <= 1 || total_items <= chunk_size || exec_ctx_addr == 0) {
        cb(0, total_items, cb_arg);
        return;
    }
    int64_t max_chunks = (total_items - 1) / chunk_size + 1;
    if (nthreads > max_chunks) nthreads = max_chunks;
    if (nthreads <= 1) {
        cb(0, total_items, cb_arg);
        return;
    }
    DfmParExecCtx *ectx = (DfmParExecCtx *)(uintptr_t)exec_ctx_addr;
    if (ectx->online_cpus > 0) {
        int64_t hw_cap = (int64_t)ectx->online_cpus * 2;
        if (nthreads > hw_cap) nthreads = hw_cap;
    }
    if (nthreads <= 1) {
        cb(0, total_items, cb_arg);
        return;
    }
    DfmRangeJob job;
    memset(&job, 0, sizeof(job));
    job.cb_fn = cb;
    job.cb_arg = cb_arg;
    job.total_items = total_items;
    job.chunk_size = chunk_size;
    atomic_init(&job.next_pos, 0);
    atomic_init(&job.err_rc, 0);
    if (dispatch_range_job(
            &job, nthreads, ectx->online_cpus, ectx->aff_bytes, ectx->aff_len
#if defined(__linux__)
            , ectx->saved_aff
#endif
        ) != 0) {
        run_range_job_stealing(&job);
    }
}

/* ---------------- Large-Stack CPU Trampoline Pool ---------------- */

static size_t dfm_caller_stack_size(void) {
    static _Thread_local int cached = 0;
    static _Thread_local size_t cached_size = 0;
    if (cached) {
        return cached_size;
    }
    size_t sz = 0;
#if defined(__linux__)
    pthread_attr_t attr;
    if (pthread_getattr_np(pthread_self(), &attr) == 0) {
        size_t attr_sz = 0;
        if (pthread_attr_getstacksize(&attr, &attr_sz) == 0) {
            sz = attr_sz;
        }
        pthread_attr_destroy(&attr);
    }
#elif defined(__APPLE__)
    sz = pthread_get_stacksize_np(pthread_self());
#endif
    cached_size = sz;
    cached = 1;
    return sz;
}

static void dfm_run_trampoline_job(DfmTrampolineJob *job) {
#if defined(__linux__)
    DfmSavedAffinity saved_aff;
    dfm_enter_cpu_affinity(job->aff_bytes, job->aff_len, &saved_aff);
#endif
    if (job->abi_kind == DFM_ABI_RAW) {
        job->rc = ((dfm_raw_fn)job->fn_ptr)(job->inputs, job->outputs);
    } else {
        DfmParExecCtx par_ctx;
        par_ctx.online_cpus = job->online_cpus;
        par_ctx.aff_bytes = job->aff_bytes;
        par_ctx.aff_len = job->aff_len;
#if defined(__linux__)
        par_ctx.saved_aff = &saved_aff;
#endif
        job->dims_ptr[job->num_dims + DFM_CPU_DIMS_TAIL_THREADS] = job->resolved_threads;
        job->dims_ptr[job->num_dims + DFM_CPU_DIMS_TAIL_PAR_FN] = (int64_t)(uintptr_t)&dfm_cpu_par_range;
        job->dims_ptr[job->num_dims + DFM_CPU_DIMS_TAIL_PAR_CTX] = (int64_t)(uintptr_t)&par_ctx;
        job->rc = ((dfm_entry_fn)job->fn_ptr)(
            job->inputs, job->outputs, job->cpu_ctx_addr, job->dims_ptr, job->num_dims
        );
    }
#if defined(__linux__)
    dfm_leave_cpu_affinity(&saved_aff);
#endif
}

static void *dfm_trampoline_worker_entry(void *arg) {
    DfmTrampolineSlot *slot = (DfmTrampolineSlot *)arg;
#if defined(__APPLE__)
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
    pthread_mutex_lock(&slot->lock);
    for (;;) {
        while (!slot->has_work && !slot->shutdown) {
            pthread_cond_wait(&slot->work_cond, &slot->lock);
        }
        if (!slot->has_work && slot->shutdown) {
            break;
        }
        DfmTrampolineJob *job = slot->job;
        slot->has_work = 0;
        pthread_mutex_unlock(&slot->lock);

        dfm_run_trampoline_job(job);

        pthread_mutex_lock(&slot->lock);
        slot->done = 1;
        pthread_cond_signal(&slot->done_cond);
    }
    pthread_mutex_unlock(&slot->lock);
    atomic_store_explicit(&slot->worker_exited, 1, memory_order_release);
    return NULL;
}

static void *dfm_trampoline_oneshot_entry(void *arg) {
#if defined(__APPLE__)
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
    dfm_run_trampoline_job((DfmTrampolineJob *)arg);
    return NULL;
}

static int dfm_trampoline_exec_oneshot(DfmTrampolineJob *job) {
    pthread_attr_t attr;
    if (pthread_attr_init(&attr) != 0) {
        return -1;
    }
    size_t stack_sz = dfm_effective_stack_size(DFM_TRAMPOLINE_STACK_BYTES);
    if (pthread_attr_setstacksize(&attr, stack_sz) != 0) {
        pthread_attr_destroy(&attr);
        return -1;
    }
    pthread_t tid;
    int rc = pthread_create(&tid, &attr, dfm_trampoline_oneshot_entry, job);
    pthread_attr_destroy(&attr);
    if (rc != 0) {
        return -1;
    }
    if (pthread_join(tid, NULL) != 0) {
        return -1;
    }
    return 0;
}

static pthread_once_t g_trampoline_atexit_once = PTHREAD_ONCE_INIT;

static void dfm_trampoline_atexit_drain(void) {
    DfmRtState *rt_state = get_rt();
    DfmStackTrampolinePool *pool = &rt_state->trampoline_pool;
    int64_t owner = atomic_load_explicit(&pool->owner_pid, memory_order_acquire);
    if (owner == 0 || owner != (int64_t)getpid()) {
        return;
    }
    if (atomic_exchange_explicit(&pool->atexit_ran, 1, memory_order_acq_rel) != 0) {
        return;
    }

    pthread_mutex_lock(&pool->pool_lock);
    pool->shutting_down = 1;
    int count = pool->slot_count;
    int started_flags[DFM_TRAMPOLINE_MAX_SLOTS];
    for (int i = 0; i < count; i++) {
        started_flags[i] = pool->slots[i].started;
    }
    pthread_mutex_unlock(&pool->pool_lock);

    for (int i = 0; i < count; i++) {
        if (!started_flags[i]) continue;
        DfmTrampolineSlot *s = &pool->slots[i];
        pthread_mutex_lock(&s->lock);
        s->shutdown = 1;
        pthread_cond_signal(&s->work_cond);
        pthread_mutex_unlock(&s->lock);
    }

    int joined[DFM_TRAMPOLINE_MAX_SLOTS];
    memset(joined, 0, sizeof(joined));
    int remaining = 0;
    for (int i = 0; i < count; i++) {
        if (started_flags[i]) {
            remaining++;
        }
    }

    for (int wait_ms = 0; remaining > 0 && wait_ms <= 2000; wait_ms++) {
        for (int i = 0; i < count; i++) {
            if (!started_flags[i] || joined[i]) continue;
            DfmTrampolineSlot *s = &pool->slots[i];
            if (atomic_load_explicit(&s->worker_exited, memory_order_acquire) != 0) {
                if (pthread_join(s->tid, NULL) == 0) {
                    joined[i] = 1;
                }
                started_flags[i] = 0;
                remaining--;
            }
        }
        if (remaining > 0 && wait_ms < 2000) {
            struct timespec ts = { .tv_sec = 0, .tv_nsec = 1000000L };
            nanosleep(&ts, NULL);
        }
    }

    uint32_t joined_mask = 0;
    for (int i = 0; i < count; i++) {
        if (joined[i]) {
            joined_mask |= (1u << (unsigned)i);
        }
    }

    uint32_t destroy_mask = 0;
    if (joined_mask != 0) {
        for (int wait_ms = 0; wait_ms <= 200; wait_ms++) {
            pthread_mutex_lock(&pool->pool_lock);
            uint32_t busy = pool->busy_mask;
            uint32_t ready = joined_mask & ~busy & ~destroy_mask;
            if (ready != 0) {
                for (int i = 0; i < count; i++) {
                    if (ready & (1u << (unsigned)i)) {
                        pool->slots[i].started = 0;
                    }
                }
                destroy_mask |= ready;
            }
            int all_ready = (destroy_mask == joined_mask);
            pthread_mutex_unlock(&pool->pool_lock);
            if (all_ready) {
                break;
            }
            if (wait_ms < 200) {
                struct timespec ts = { .tv_sec = 0, .tv_nsec = 1000000L };
                nanosleep(&ts, NULL);
            }
        }
        for (int i = 0; i < count; i++) {
            if (destroy_mask & (1u << (unsigned)i)) {
                DfmTrampolineSlot *s = &pool->slots[i];
                pthread_cond_destroy(&s->done_cond);
                pthread_cond_destroy(&s->work_cond);
                pthread_mutex_destroy(&s->lock);
            }
        }
    }
}

static void dfm_register_trampoline_atexit(void) {
    (void)atexit(dfm_trampoline_atexit_drain);
}

static int dfm_trampoline_exec(DfmTrampolineJob *job) {
    if (!g_dfm_priv.pinned) {
        return dfm_trampoline_exec_oneshot(job);
    }

    DfmRtState *rt_state = get_rt();
    DfmStackTrampolinePool *pool = &rt_state->trampoline_pool;
    int64_t cur_pid = (int64_t)getpid();
    int64_t owner = atomic_load_explicit(&pool->owner_pid, memory_order_acquire);
    if (owner == 0) {
        int64_t expected = 0;
        if (!atomic_compare_exchange_strong_explicit(
                &pool->owner_pid, &expected, cur_pid,
                memory_order_acq_rel, memory_order_acquire)) {
            owner = expected;
        } else {
            owner = cur_pid;
        }
    }
    if (owner != cur_pid) {
        return dfm_trampoline_exec_oneshot(job);
    }
    pthread_once(&g_trampoline_atexit_once, dfm_register_trampoline_atexit);

    int idx = -1;
    DfmTrampolineSlot *slot = NULL;

    pthread_mutex_lock(&pool->pool_lock);
    if (pool->shutting_down) {
        pthread_mutex_unlock(&pool->pool_lock);
        return dfm_trampoline_exec_oneshot(job);
    }

    for (int i = 0; i < pool->slot_count; i++) {
        if (pool->slots[i].started && (pool->busy_mask & (1u << (unsigned)i)) == 0) {
            pool->busy_mask |= (1u << (unsigned)i);
            idx = i;
            slot = &pool->slots[i];
            break;
        }
    }

    if (slot == NULL && pool->slot_count < DFM_TRAMPOLINE_MAX_SLOTS) {
        int next_idx = pool->slot_count;
        DfmTrampolineSlot *s = &pool->slots[next_idx];
        memset(s, 0, sizeof(*s));
        if (pthread_mutex_init(&s->lock, NULL) != 0) {
            pthread_mutex_unlock(&pool->pool_lock);
            return -1;
        }
        if (pthread_cond_init(&s->work_cond, NULL) != 0) {
            pthread_mutex_destroy(&s->lock);
            pthread_mutex_unlock(&pool->pool_lock);
            return -1;
        }
        if (pthread_cond_init(&s->done_cond, NULL) != 0) {
            pthread_cond_destroy(&s->work_cond);
            pthread_mutex_destroy(&s->lock);
            pthread_mutex_unlock(&pool->pool_lock);
            return -1;
        }
        atomic_init(&s->worker_exited, 0);

        pthread_attr_t attr;
        if (pthread_attr_init(&attr) != 0) {
            pthread_cond_destroy(&s->done_cond);
            pthread_cond_destroy(&s->work_cond);
            pthread_mutex_destroy(&s->lock);
            pthread_mutex_unlock(&pool->pool_lock);
            return -1;
        }
        size_t stack_sz = dfm_effective_stack_size(DFM_TRAMPOLINE_STACK_BYTES);
        if (pthread_attr_setstacksize(&attr, stack_sz) != 0) {
            pthread_attr_destroy(&attr);
            pthread_cond_destroy(&s->done_cond);
            pthread_cond_destroy(&s->work_cond);
            pthread_mutex_destroy(&s->lock);
            pthread_mutex_unlock(&pool->pool_lock);
            return -1;
        }

        int crc = pthread_create(&s->tid, &attr, dfm_trampoline_worker_entry, s);
        pthread_attr_destroy(&attr);
        if (crc != 0) {
            pthread_cond_destroy(&s->done_cond);
            pthread_cond_destroy(&s->work_cond);
            pthread_mutex_destroy(&s->lock);
            pthread_mutex_unlock(&pool->pool_lock);
            return -1;
        }
        s->started = 1;
        pool->slot_count = next_idx + 1;
        pool->busy_mask |= (1u << (unsigned)next_idx);
        idx = next_idx;
        slot = s;
    }
    pthread_mutex_unlock(&pool->pool_lock);

    if (slot == NULL) {
        return dfm_trampoline_exec_oneshot(job);
    }

    int ran_on_slot = 0;
    pthread_mutex_lock(&slot->lock);
    if (!slot->shutdown) {
        slot->job = job;
        slot->done = 0;
        slot->has_work = 1;
        pthread_cond_signal(&slot->work_cond);
        while (!slot->done) {
            pthread_cond_wait(&slot->done_cond, &slot->lock);
        }
        slot->job = NULL;
        slot->done = 0;
        ran_on_slot = 1;
    }
    pthread_mutex_unlock(&slot->lock);

    pthread_mutex_lock(&pool->pool_lock);
    pool->busy_mask &= ~(1u << (unsigned)idx);
    pthread_mutex_unlock(&pool->pool_lock);

    if (!ran_on_slot) {
        return dfm_trampoline_exec_oneshot(job);
    }
    return 0;
}

/*
 * cpu_invoke(cpu_ctx | nil, kernel, inputs, output_sizes, dims_tuple, total_items, num_threads, cpu_ids_bin | nil)
 */
static ERL_NIF_TERM nif_cpu_invoke(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 8) return enif_make_badarg(env);

    uint64_t cpu_ctx_addr = 0;
    DfmKernel *k = NULL;
    unsigned int in_len = 0, out_len = 0;
    ErlNifSInt64 total_items = 0;
    int num_threads = 1;
    const uint8_t *aff_bytes = NULL;
    size_t aff_len = 0;

    if (!parse_cpu_ctx_opt(env, argv[0], &cpu_ctx_addr) ||
        !enif_get_resource(env, argv[1], DFM_KERNEL_TYPE, (void **)&k) || !k || !k->fn_ptr ||
        !enif_get_list_length(env, argv[2], &in_len) ||
        !enif_get_list_length(env, argv[3], &out_len) ||
        !enif_get_int64(env, argv[5], &total_items) || total_items < 0 ||
        !enif_get_int(env, argv[6], &num_threads) || num_threads < 1 ||
        !parse_cpu_ids_opt(env, argv[7], &aff_bytes, &aff_len)) {
        return enif_make_badarg(env);
    }

    int64_t dims_stack[DFM_STACK_DIMS_CAP + DFM_CPU_DIMS_TAIL_SLOTS];
    int64_t *dims_ptr = NULL;
    int64_t num_dims = 0;
    int dims_rc = parse_dims_tuple(
        env, argv[4], dims_stack,
        DFM_STACK_DIMS_CAP + DFM_CPU_DIMS_TAIL_SLOTS, DFM_CPU_DIMS_TAIL_SLOTS,
        &dims_ptr, &num_dims
    );
    if (dims_rc <= 0) {
        return dims_rc < 0 ? make_error_binary(env, "out of memory") : enif_make_badarg(env);
    }

    uint64_t in_stack[DFM_STACK_IO_CAP];
    uint64_t out_stack[DFM_STACK_IO_CAP];
    ERL_NIF_TERM term_stack[DFM_STACK_IO_CAP];

    uint64_t *in_ptrs = (in_len <= DFM_STACK_IO_CAP) ? in_stack : (uint64_t *)malloc(in_len * sizeof(uint64_t));
    uint64_t *out_ptrs = (out_len <= DFM_STACK_IO_CAP) ? out_stack : (uint64_t *)malloc(out_len * sizeof(uint64_t));
    ERL_NIF_TERM *out_terms = (out_len <= DFM_STACK_IO_CAP) ? term_stack : (ERL_NIF_TERM *)malloc(out_len * sizeof(ERL_NIF_TERM));

    ERL_NIF_TERM result;
#if defined(__linux__)
    DfmSavedAffinity saved_aff;
    saved_aff.orig_set = NULL;
    saved_aff.orig_size = 0;
    saved_aff.active = 0;
#endif
    if ((in_len > 0 && !in_ptrs) || (out_len > 0 && (!out_ptrs || !out_terms))) {
        result = make_error_binary(env, "out of memory");
        goto out;
    }

    ERL_NIF_TERM cur = argv[2], head;
    for (unsigned int i = 0; i < in_len; i++) {
        ErlNifBinary bin;
        if (!enif_get_list_cell(env, cur, &head, &cur) || !enif_inspect_binary(env, head, &bin)) {
            result = enif_make_badarg(env);
            goto out;
        }
        in_ptrs[i] = (uint64_t)(uintptr_t)bin.data;
    }

    cur = argv[3];
    for (unsigned int j = 0; j < out_len; j++) {
        ErlNifSInt64 sz = 0;
        if (!enif_get_list_cell(env, cur, &head, &cur) || !enif_get_int64(env, head, &sz) || sz < 0) {
            result = enif_make_badarg(env);
            goto out;
        }
        unsigned char *buf = enif_make_new_binary(env, (size_t)sz, &out_terms[j]);
        if (!buf && sz > 0) {
            result = make_error_binary(env, "out of memory");
            goto out;
        }
        if (k->abi_kind == DFM_ABI_RANGE && total_items == 0 && buf != NULL && sz > 0) {
            memset(buf, 0, (size_t)sz);
        }
        out_ptrs[j] = (uint64_t)(uintptr_t)buf;
    }

    int needs_trampoline =
        ((k->abi_kind == DFM_ABI_ENTRY && cpu_ctx_addr != 0) ||
         k->abi_kind == DFM_ABI_RAW) &&
        (dfm_caller_stack_size() < DFM_LARGE_STACK_MIN_BYTES);

#if defined(__linux__)
    if (!needs_trampoline && !(k->abi_kind == DFM_ABI_RANGE && total_items == 0)) {
        dfm_enter_cpu_affinity(aff_bytes, aff_len, &saved_aff);
    }
#endif

    int32_t rc = 0;
    if (needs_trampoline) {
        long online_cpus = 0;
        int64_t resolved_threads = 1;
        if (k->abi_kind == DFM_ABI_ENTRY) {
            online_cpus = sysconf(_SC_NPROCESSORS_ONLN);
            resolved_threads = (int64_t)num_threads;
            if (online_cpus > 0) {
                int64_t hw_cap = (int64_t)online_cpus * 2;
                if (resolved_threads > hw_cap) resolved_threads = hw_cap;
            }
            if (resolved_threads < 1) resolved_threads = 1;
        }
        DfmTrampolineJob tjob;
        tjob.abi_kind = k->abi_kind;
        tjob.fn_ptr = k->fn_ptr;
        tjob.inputs = in_ptrs;
        tjob.outputs = out_ptrs;
        tjob.cpu_ctx_addr = cpu_ctx_addr;
        tjob.dims_ptr = dims_ptr;
        tjob.num_dims = num_dims;
        tjob.resolved_threads = resolved_threads;
        tjob.online_cpus = online_cpus;
        tjob.aff_bytes = aff_bytes;
        tjob.aff_len = aff_len;
        tjob.rc = 0;
        if (dfm_trampoline_exec(&tjob) != 0) {
            result = make_error_binary(env, "failed to create large-stack CPU worker thread");
            goto out;
        }
        rc = tjob.rc;
    } else if (k->abi_kind == DFM_ABI_RAW) {
        rc = ((dfm_raw_fn)k->fn_ptr)(in_ptrs, out_ptrs);
    } else if (k->abi_kind == DFM_ABI_ENTRY) {
        long online_cpus = sysconf(_SC_NPROCESSORS_ONLN);
        int64_t resolved_threads = (int64_t)num_threads;
        if (online_cpus > 0) {
            int64_t hw_cap = (int64_t)online_cpus * 2;
            if (resolved_threads > hw_cap) resolved_threads = hw_cap;
        }
        if (resolved_threads < 1) resolved_threads = 1;
        DfmParExecCtx par_ctx;
        par_ctx.online_cpus = online_cpus;
        par_ctx.aff_bytes = aff_bytes;
        par_ctx.aff_len = aff_len;
#if defined(__linux__)
        par_ctx.saved_aff = &saved_aff;
#endif
        dims_ptr[num_dims + DFM_CPU_DIMS_TAIL_THREADS] = resolved_threads;
        dims_ptr[num_dims + DFM_CPU_DIMS_TAIL_PAR_FN] = (int64_t)(uintptr_t)&dfm_cpu_par_range;
        dims_ptr[num_dims + DFM_CPU_DIMS_TAIL_PAR_CTX] = (int64_t)(uintptr_t)&par_ctx;
        rc = ((dfm_entry_fn)k->fn_ptr)(in_ptrs, out_ptrs, cpu_ctx_addr, dims_ptr, num_dims);
    } else {
        dfm_range_fn range_fn = (dfm_range_fn)k->fn_ptr;
        if (total_items == 0) {
            rc = 0;
        } else {
            int64_t nthreads = (int64_t)num_threads;
            long online_cpus = sysconf(_SC_NPROCESSORS_ONLN);
            if (online_cpus > 0) {
                int64_t hw_cap = (int64_t)online_cpus * 2;
                if (nthreads > hw_cap) nthreads = hw_cap;
            }
            if (nthreads > total_items) nthreads = total_items;

            if (nthreads <= 1) {
                rc = range_fn(in_ptrs, out_ptrs, 0, total_items, cpu_ctx_addr, dims_ptr, num_dims);
            } else {
                int64_t target_chunks = nthreads * 8;
                int64_t chunk = (total_items - 1) / target_chunks + 1;
                if (chunk < 1024) chunk = 1024;
                chunk = (chunk > INT64_MAX - 63) ? total_items : ((chunk + 63) & ~((int64_t)63));
                if (chunk > total_items) chunk = total_items;
                int64_t max_useful = (total_items - 1) / chunk + 1;
                if (nthreads > max_useful) nthreads = max_useful;

                if (nthreads <= 1) {
                    rc = range_fn(in_ptrs, out_ptrs, 0, total_items, cpu_ctx_addr, dims_ptr, num_dims);
                } else {
                    DfmRangeJob job;
                    memset(&job, 0, sizeof(job));
                    job.fn = range_fn;
                    job.cpu_ctx_addr = cpu_ctx_addr;
                    job.inputs = in_ptrs;
                    job.outputs = out_ptrs;
                    job.dims = dims_ptr;
                    job.num_dims = num_dims;
                    job.total_items = total_items;
                    job.chunk_size = chunk;
                    atomic_init(&job.next_pos, 0);
                    atomic_init(&job.err_rc, 0);

                    if (dispatch_range_job(
                            &job,
                            nthreads,
                            online_cpus,
                            aff_bytes,
                            aff_len
#if defined(__linux__)
                            ,
                            &saved_aff
#endif
                        ) != 0) {
                        result = make_error_binary(env, "out of memory");
                        goto out;
                    }
                    rc = atomic_load_explicit(&job.err_rc, memory_order_acquire);
                }
            }
        }
    }

    if (rc != 0) {
        result = make_error_tagged(env, g_atoms.kernel_error, enif_make_int(env, rc));
    } else {
        result = enif_make_tuple2(env, g_atoms.ok, enif_make_list_from_array(env, out_terms, out_len));
    }

out:
#if defined(__linux__)
    dfm_leave_cpu_affinity(&saved_aff);
#endif
    if (dims_ptr && dims_ptr != dims_stack) free(dims_ptr);
    if (in_ptrs != in_stack) free(in_ptrs);
    if (out_ptrs != out_stack) free(out_ptrs);
    if (out_terms != term_stack) free(out_terms);
    return result;
}
