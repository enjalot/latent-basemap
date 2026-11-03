"""Cost-only original R1 A/B slice ladder, fresh initializers at every rung."""
from pathlib import Path
import gc, hashlib, sys, time, traceback
from .durable_common import bind, checked, read, write


def main(path):
    from .owner_p4_worker_v1 import environment
    spec = read(path); out = Path(spec['output'])
    (out/'retained').mkdir(parents=True, exist_ok=True); (out/'scratch').mkdir(exist_ok=True)
    started = time.monotonic()
    try:
        np, torch, guard = environment(spec)
        from .p2r1_native_events_v1 import RootLaw
        from .p2r1_training_v2 import PairedRoot, SLICE_LADDER, exact
        from .owner_p3_serving_v1 import tensor_digest
        from .owner_r4_assets_v1 import save_array
        from .p4_training_v5 import atomic_torch_save
        prepared = read(spec['preparation_result'])['result']
        source = read(spec['graph_result'])['result']
        if not prepared['exact_event_fields_and_accepted_counters']: raise ValueError('R1 native event parity required')
        arrays = {k: np.load(checked(v), allow_pickle=False) for k, v in source['arrays'].items()}
        law = RootLaw(*(arrays[k] for k in ('ids', 'a', 'b', 'weights')),
                      identity=source['identity'], native_library=checked(prepared['native_library']))
        if law.bindings != source['law_bindings']: raise AssertionError('Original source law changed')
        device = torch.device('cuda:0'); free, total = torch.cuda.mem_get_info(device)
        torch.cuda.set_per_process_memory_fraction(min(22*1024**3, .8*free)/total, device)
        load_begin = time.monotonic()
        canonical = np.load(checked(prepared['canonical_cache']), allow_pickle=False, mmap_mode='r')
        resident = torch.empty((len(law.ids),768),device=device,dtype=torch.float32); digest = hashlib.sha256()
        for first in range(0, len(law.ids), 20000):
            values = np.array(canonical[arrays['role_order'][first:first+20000]], copy=True)
            digest.update(values.tobytes()); resident[first:first+len(values)].copy_(torch.from_numpy(values).to(device))
        canonical._mmap.close(); torch.cuda.synchronize()
        if digest.hexdigest() != prepared['canonical_stream_sha256']: raise AssertionError('Newly loaded ordered canonical bytes changed')
        load_seconds = time.monotonic()-load_begin
        anchor = np.load(checked(prepared['anchor_canonical_input']), allow_pickle=False)
        positions = np.load(checked(prepared['selections']['anchor-initialization']['positions']), allow_pickle=False)
        if not np.array_equal(resident[torch.as_tensor(positions, device=device)].cpu().numpy(), anchor):
            raise AssertionError('Resident source/anchor gather differs')
        class Reader:
            def __len__(self): return len(resident)
            def __getitem__(self, indices):
                return resident[torch.from_numpy(np.array(indices, dtype=np.int64, copy=True)).to(device)]
        reader = Reader(); anchor_tensor = torch.from_numpy(anchor)
        identity = dict(scientific=spec['scientific'], source=bind(spec['preparation_result']),
                        engine=spec['sources']['p2r1_training_v2'], purpose='Fresh32updatecostonly, neveraqualifiedproducer')
        rungs = []
        for size in SLICE_LADDER:
            if time.monotonic()-started > spec['seconds']-25:
                write(out/'result.json',dict(status='complete',result=dict(cost_ladder_complete=False,rungs=rungs,
                    reason='Bounded preparation cost exhausted; no fit admission or quality rejection.',scientific=spec['scientific']),elapsed_seconds=time.monotonic()-started));return
            gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            begin = time.monotonic(); engine = None; rec = dict(slice_size=size, status='running', steps=[]); rungs.append(rec)
            folder = out/'retained'/('slice-'+str(size)); folder.mkdir()
            try:
                engine = PairedRoot(law, reader, device=device, slice_size=size, identity=identity, anchor_inputs=anchor_tensor)
                for arm in ('A','B'):
                    if tensor_digest(engine.roots[arm].state_dict()) != prepared['initializers'][arm]['tensor_state_sha256']:
                        raise AssertionError('Fresh R1 initializer mismatch: '+arm)
                for update in range(32):
                    rec['steps'].append(engine.step(witness=update in (0,15,31)))
                    write(out/'progress.json',dict(rungs=rungs,elapsed_seconds=time.monotonic()-started))
                checkpoint = engine.state_dict()
                saved_path=out/'scratch'/('paired-slice-'+str(size)+'.pt')
                atomic_torch_save(saved_path,checkpoint)
                # Actual persisted complete state can restore a fresh independent engine.
                if size == SLICE_LADDER[0]:
                    before = engine.step(witness=True)
                    expected = engine.state_dict(); del engine; engine = None; gc.collect()
                    restored = PairedRoot(law, reader, device=device, slice_size=size, identity=identity, anchor_inputs=anchor_tensor)
                    persisted=torch.load(saved_path,map_location='cpu',weights_only=False)
                    exact(persisted,checkpoint,'R1 persisted checkpoint bytes')
                    restored.restore(persisted)
                    after = restored.step(witness=True)
                    exact(restored.state_dict(),expected,'R1 persisted32→33 continuation')
                    if before['event_sha256'] != after['event_sha256']: raise AssertionError('R1 restart tape changed')
                    rec['resume_32_to_33_exact'] = True
                    del restored,expected,persisted; gc.collect()
                    engine = PairedRoot(law, reader, device=device, slice_size=size, identity=identity, anchor_inputs=anchor_tensor)
                    engine.restore(checkpoint)
                exports = {}
                with torch.no_grad():
                    for arm, root in engine.roots.items():
                        atomic_torch_save(folder/(arm+'-model.pt'),dict(model=root.state_dict(),successful_updates=32,pilot=True))
                        from .p2r1_components_v1 import batch_checks
                        with batch_checks(): y,p,_,_ = root(resident[:32])
                        exports[arm]=dict(model=bind(folder/(arm+'-model.pt')),
                            overview=save_array(folder/(arm+'-overview.npy'),y.cpu().numpy()),
                            code=save_array(folder/(arm+'-code.npy'),p.cpu().numpy()))
                rec.update(status='complete',successful_paired_updates=32,exports=exports,
                    mean_complete_pair_seconds=sum(v['full_step_seconds'] for v in rec['steps'])/32,
                    checkpoint=bind(out/'scratch'/('paired-slice-'+str(size)+'.pt')))
                del checkpoint
            except torch.cuda.OutOfMemoryError as exc:
                rec.update(status='slice_exceeds_memory',reason=str(exc),scope='Only this accumulation slice, no scientific rejection.')
            finally:
                rec.update(elapsed_seconds=time.monotonic()-begin,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                           peak_reserved_bytes=torch.cuda.max_memory_reserved())
                if engine is not None: del engine
                gc.collect(); torch.cuda.empty_cache(); write(out/'progress.json',dict(rungs=rungs,elapsed_seconds=time.monotonic()-started))
        valid = [v for v in rungs if v['status']=='complete' and v['peak_reserved_bytes'] <= .8*free]
        if not valid: raise RuntimeError('No common original R1 slice completed within measured memory')
        chosen = min(valid,key=lambda v:(v['mean_complete_pair_seconds'],v['slice_size']))
        write(out/'result.json',dict(status='complete',result=dict(cost_ladder_complete=True,rungs=rungs,
            selected_slice=chosen['slice_size'],mean_complete_pair_seconds=chosen['mean_complete_pair_seconds'],
            variable_fit_forecast_seconds={str(u):1.25*u*chosen['mean_complete_pair_seconds'] for u in (81920,163840)},
            source_load_and_hash_seconds=load_seconds,source_tensor_bytes=resident.numel()*resident.element_size(),
            available_device_bytes_at_admission=free,ordinary_FP32_no_TF32=True,source_occurrence_order_preserved=True,
            source=bind(spec['preparation_result']),scientific=spec['scientific'],
            scope='Complete original32update-per-slice ladder, allfresh R1 A/B pairs. Variableforecastincludesactualsnapshot/gather/event/finite/replay-path/commit overhead; full production fixedcosts and longer512+4096pilot remain required if plausible within originalqualificationtotal. No fittedquality, producerqualification or whole-familynegative.'),elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':main(sys.argv[1])
