quote
    D_lvl = ((ex.bodies[1]).body.body.cond.args[1]).tns.bind.lvl
    D_lvl_stop = D_lvl.shape
    D_lvl_2 = D_lvl.lvl
    D_lvl_2_stop = D_lvl_2.shape
    D_lvl_3 = D_lvl_2.lvl
    D_lvl_3_val = D_lvl_3.val
    D_bm_lvl = ((ex.bodies[1]).body.body.body.body.cond.args[1]).tns.bind.lvl
    D_bm_lvl_stop = D_bm_lvl.shape
    D_bm_lvl_2 = D_bm_lvl.lvl
    D_bm_lvl_2_ptr = D_bm_lvl_2.ptr
    D_bm_lvl_2_srt = D_bm_lvl_2.srt
    D_bm_lvl_2_stop = D_bm_lvl_2.shape
    active_lvl = (((ex.bodies[1]).body.body.body.body.cond.args[2]).args[1]).tns.bind.lvl
    active_lvl_stop = active_lvl.shape
    active_lvl_2 = active_lvl.lvl
    active_lvl_2_ptr = active_lvl_2.ptr
    active_lvl_2_srt = active_lvl_2.srt
    active_lvl_2_stop = active_lvl_2.shape
    A_lvl = (ex.bodies[1]).body.body.body.body.body.lhs.tns.bind.lvl
    A_lvl_stop = A_lvl.shape
    A_lvl_2 = A_lvl.lvl
    A_lvl_2_stop = A_lvl_2.shape
    A_lvl_3 = A_lvl_2.lvl
    A_lvl_3_val = A_lvl_3.val
    D_bm_lvl_stop == D_lvl_2_stop || throw(DimensionMismatch("mismatched dimension limits ($(D_bm_lvl_stop) != $(D_lvl_2_stop))"))
    D_bm_lvl_stop == active_lvl_2_stop || throw(DimensionMismatch("mismatched dimension limits ($(D_bm_lvl_stop) != $(active_lvl_2_stop))"))
    active_lvl_stop == D_lvl_stop || throw(DimensionMismatch("mismatched dimension limits ($(active_lvl_stop) != $(D_lvl_stop))"))
    active_lvl_2_stop == D_bm_lvl_2_stop || throw(DimensionMismatch("mismatched dimension limits ($(active_lvl_2_stop) != $(D_bm_lvl_2_stop))"))
    D_bm_lvl_stop == active_lvl_stop || throw(DimensionMismatch("mismatched dimension limits ($(D_bm_lvl_stop) != $(active_lvl_stop))"))
    active_lvl_2_stop == A_lvl_2_stop || throw(DimensionMismatch("mismatched dimension limits ($(active_lvl_2_stop) != $(A_lvl_2_stop))"))
    active_lvl_stop == A_lvl_stop || throw(DimensionMismatch("mismatched dimension limits ($(active_lvl_stop) != $(A_lvl_stop))"))
    D_lvl_2_stop == active_lvl_2_stop || throw(DimensionMismatch("mismatched dimension limits ($(D_lvl_2_stop) != $(active_lvl_2_stop))"))
    D_bm_lvl_stop == D_lvl_stop || throw(DimensionMismatch("mismatched dimension limits ($(D_bm_lvl_stop) != $(D_lvl_stop))"))
    for j_6 = 1:active_lvl_stop
        D_lvl_q = (1 - 1) * D_lvl_stop + j_6
        active_lvl_q = (1 - 1) * active_lvl_stop + j_6
        A_lvl_q = (1 - 1) * A_lvl_stop + j_6
        active_lvl_2_r = active_lvl_2_ptr[active_lvl_q]
        active_lvl_2_r_stop = active_lvl_2_ptr[active_lvl_q + 1]
        if active_lvl_2_r != 0 && active_lvl_2_r < active_lvl_2_r_stop
            active_lvl_2_i_stop = last(active_lvl_2_srt[active_lvl_2_r_stop - 1])
        else
            active_lvl_2_i_stop = 0
        end
        phase_stop = min(D_bm_lvl_stop, active_lvl_2_i_stop)
        if phase_stop >= 1
            k = 1
            while active_lvl_2_r + 1 < active_lvl_2_r_stop && last(active_lvl_2_srt[active_lvl_2_r]) < 1
                active_lvl_2_r += 1
            end
            while true
                active_lvl_2_i = last(active_lvl_2_srt[active_lvl_2_r])
                if active_lvl_2_i < phase_stop
                    for k_10 = k:-1 + active_lvl_2_i
                        D_lvl_2_q = (D_lvl_q - 1) * D_lvl_2_stop + k_10
                        D_bm_lvl_q = (1 - 1) * D_bm_lvl_stop + k_10
                        active_lvl_q_2 = (1 - 1) * active_lvl_stop + k_10
                        D_lvl_q_2 = (1 - 1) * D_lvl_stop + k_10
                        D_lvl_3_val_2 = D_lvl_3_val[D_lvl_2_q]
                        cond = D_lvl_3_val_2 < Inf
                        if cond
                            D_bm_lvl_2_r = D_bm_lvl_2_ptr[D_bm_lvl_q]
                            D_bm_lvl_2_r_stop = D_bm_lvl_2_ptr[D_bm_lvl_q + 1]
                            if D_bm_lvl_2_r != 0 && D_bm_lvl_2_r < D_bm_lvl_2_r_stop
                                D_bm_lvl_2_i_stop = last(D_bm_lvl_2_srt[D_bm_lvl_2_r_stop - 1])
                            else
                                D_bm_lvl_2_i_stop = 0
                            end
                            active_lvl_2_r_2 = active_lvl_2_ptr[active_lvl_q_2]
                            active_lvl_2_r_stop_2 = active_lvl_2_ptr[active_lvl_q_2 + 1]
                            if active_lvl_2_r_2 != 0 && active_lvl_2_r_2 < active_lvl_2_r_stop_2
                                active_lvl_2_i_stop_2 = last(active_lvl_2_srt[active_lvl_2_r_stop_2 - 1])
                            else
                                active_lvl_2_i_stop_2 = 0
                            end
                            phase_stop_3 = min(D_lvl_2_stop, D_bm_lvl_2_i_stop, active_lvl_2_i_stop_2)
                            if phase_stop_3 >= 1
                                i = 1
                                while D_bm_lvl_2_r + 1 < D_bm_lvl_2_r_stop && last(D_bm_lvl_2_srt[D_bm_lvl_2_r]) < 1
                                    D_bm_lvl_2_r += 1
                                end
                                while active_lvl_2_r_2 + 1 < active_lvl_2_r_stop_2 && last(active_lvl_2_srt[active_lvl_2_r_2]) < 1
                                    active_lvl_2_r_2 += 1
                                end
                                while i <= phase_stop_3
                                    D_bm_lvl_2_i = last(D_bm_lvl_2_srt[D_bm_lvl_2_r])
                                    active_lvl_2_i_2 = last(active_lvl_2_srt[active_lvl_2_r_2])
                                    phase_stop_4 = min(active_lvl_2_i_2, phase_stop_3, D_bm_lvl_2_i)
                                    if D_bm_lvl_2_i == phase_stop_4 && active_lvl_2_i_2 == phase_stop_4
                                        A_lvl_2_q = (A_lvl_q - 1) * A_lvl_2_stop + phase_stop_4
                                        D_lvl_2_q_2 = (D_lvl_q_2 - 1) * D_lvl_2_stop + phase_stop_4
                                        D_lvl_3_val_3 = D_lvl_3_val[D_lvl_2_q_2]
                                        A_lvl_3_val[A_lvl_2_q] = min(D_lvl_3_val_2 + D_lvl_3_val_3, A_lvl_3_val[A_lvl_2_q])
                                        D_bm_lvl_2_r += 1
                                        active_lvl_2_r_2 += 1
                                    elseif active_lvl_2_i_2 == phase_stop_4
                                        active_lvl_2_r_2 += 1
                                    elseif D_bm_lvl_2_i == phase_stop_4
                                        D_bm_lvl_2_r += 1
                                    end
                                    i = phase_stop_4 + 1
                                end
                            end
                        end
                    end
                    D_lvl_2_q = (D_lvl_q - 1) * D_lvl_2_stop + active_lvl_2_i
                    D_bm_lvl_q = (1 - 1) * D_bm_lvl_stop + active_lvl_2_i
                    D_lvl_q_2 = (1 - 1) * D_lvl_stop + active_lvl_2_i
                    D_lvl_3_val_4 = D_lvl_3_val[D_lvl_2_q]
                    cond_2 = D_lvl_3_val_4 < Inf
                    if cond_2
                        D_bm_lvl_2_r_2 = D_bm_lvl_2_ptr[D_bm_lvl_q]
                        D_bm_lvl_2_r_stop_2 = D_bm_lvl_2_ptr[D_bm_lvl_q + 1]
                        if D_bm_lvl_2_r_2 != 0 && D_bm_lvl_2_r_2 < D_bm_lvl_2_r_stop_2
                            D_bm_lvl_2_i_stop_2 = last(D_bm_lvl_2_srt[D_bm_lvl_2_r_stop_2 - 1])
                        else
                            D_bm_lvl_2_i_stop_2 = 0
                        end
                        phase_stop_8 = min(D_lvl_2_stop, D_bm_lvl_2_i_stop_2)
                        if phase_stop_8 >= 1
                            while D_bm_lvl_2_r_2 + 1 < D_bm_lvl_2_r_stop_2 && last(D_bm_lvl_2_srt[D_bm_lvl_2_r_2]) < 1
                                D_bm_lvl_2_r_2 += 1
                            end
                            while true
                                D_bm_lvl_2_i_2 = last(D_bm_lvl_2_srt[D_bm_lvl_2_r_2])
                                if D_bm_lvl_2_i_2 < phase_stop_8
                                    A_lvl_2_q_2 = (A_lvl_q - 1) * A_lvl_2_stop + D_bm_lvl_2_i_2
                                    D_lvl_2_q_3 = (D_lvl_q_2 - 1) * D_lvl_2_stop + D_bm_lvl_2_i_2
                                    D_lvl_3_val_5 = D_lvl_3_val[D_lvl_2_q_3]
                                    A_lvl_3_val[A_lvl_2_q_2] = min(D_lvl_3_val_4 + D_lvl_3_val_5, A_lvl_3_val[A_lvl_2_q_2])
                                    D_bm_lvl_2_r_2 += 1
                                else
                                    phase_stop_10 = min(phase_stop_8, D_bm_lvl_2_i_2)
                                    if D_bm_lvl_2_i_2 == phase_stop_10
                                        A_lvl_2_q_2 = (A_lvl_q - 1) * A_lvl_2_stop + phase_stop_10
                                        D_lvl_2_q_3 = (D_lvl_q_2 - 1) * D_lvl_2_stop + phase_stop_10
                                        D_lvl_3_val_6 = D_lvl_3_val[D_lvl_2_q_3]
                                        A_lvl_3_val[A_lvl_2_q_2] = min(A_lvl_3_val[A_lvl_2_q_2], D_lvl_3_val_4 + D_lvl_3_val_6)
                                        D_bm_lvl_2_r_2 += 1
                                    end
                                    break
                                end
                            end
                        end
                    end
                    active_lvl_2_r += 1
                    k = active_lvl_2_i + 1
                else
                    phase_stop_12 = min(phase_stop, active_lvl_2_i)
                    if active_lvl_2_i == phase_stop_12
                        for k_12 = k:-1 + phase_stop_12
                            D_lvl_2_q = (D_lvl_q - 1) * D_lvl_2_stop + k_12
                            D_bm_lvl_q = (1 - 1) * D_bm_lvl_stop + k_12
                            active_lvl_q_2 = (1 - 1) * active_lvl_stop + k_12
                            D_lvl_q_2 = (1 - 1) * D_lvl_stop + k_12
                            D_lvl_3_val_7 = D_lvl_3_val[D_lvl_2_q]
                            cond_3 = D_lvl_3_val_7 < Inf
                            if cond_3
                                D_bm_lvl_2_r_3 = D_bm_lvl_2_ptr[D_bm_lvl_q]
                                D_bm_lvl_2_r_stop_3 = D_bm_lvl_2_ptr[D_bm_lvl_q + 1]
                                if D_bm_lvl_2_r_3 != 0 && D_bm_lvl_2_r_3 < D_bm_lvl_2_r_stop_3
                                    D_bm_lvl_2_i_stop_3 = last(D_bm_lvl_2_srt[D_bm_lvl_2_r_stop_3 - 1])
                                else
                                    D_bm_lvl_2_i_stop_3 = 0
                                end
                                active_lvl_2_r_3 = active_lvl_2_ptr[active_lvl_q_2]
                                active_lvl_2_r_stop_3 = active_lvl_2_ptr[active_lvl_q_2 + 1]
                                if active_lvl_2_r_3 != 0 && active_lvl_2_r_3 < active_lvl_2_r_stop_3
                                    active_lvl_2_i_stop_3 = last(active_lvl_2_srt[active_lvl_2_r_stop_3 - 1])
                                else
                                    active_lvl_2_i_stop_3 = 0
                                end
                                phase_stop_13 = min(D_lvl_2_stop, D_bm_lvl_2_i_stop_3, active_lvl_2_i_stop_3)
                                if phase_stop_13 >= 1
                                    i = 1
                                    while D_bm_lvl_2_r_3 + 1 < D_bm_lvl_2_r_stop_3 && last(D_bm_lvl_2_srt[D_bm_lvl_2_r_3]) < 1
                                        D_bm_lvl_2_r_3 += 1
                                    end
                                    while active_lvl_2_r_3 + 1 < active_lvl_2_r_stop_3 && last(active_lvl_2_srt[active_lvl_2_r_3]) < 1
                                        active_lvl_2_r_3 += 1
                                    end
                                    while i <= phase_stop_13
                                        D_bm_lvl_2_i_3 = last(D_bm_lvl_2_srt[D_bm_lvl_2_r_3])
                                        active_lvl_2_i_3 = last(active_lvl_2_srt[active_lvl_2_r_3])
                                        phase_stop_14 = min(active_lvl_2_i_3, phase_stop_13, D_bm_lvl_2_i_3)
                                        if D_bm_lvl_2_i_3 == phase_stop_14 && active_lvl_2_i_3 == phase_stop_14
                                            A_lvl_2_q_3 = (A_lvl_q - 1) * A_lvl_2_stop + phase_stop_14
                                            D_lvl_2_q_4 = (D_lvl_q_2 - 1) * D_lvl_2_stop + phase_stop_14
                                            D_lvl_3_val_8 = D_lvl_3_val[D_lvl_2_q_4]
                                            A_lvl_3_val[A_lvl_2_q_3] = min(D_lvl_3_val_7 + D_lvl_3_val_8, A_lvl_3_val[A_lvl_2_q_3])
                                            D_bm_lvl_2_r_3 += 1
                                            active_lvl_2_r_3 += 1
                                        elseif active_lvl_2_i_3 == phase_stop_14
                                            active_lvl_2_r_3 += 1
                                        elseif D_bm_lvl_2_i_3 == phase_stop_14
                                            D_bm_lvl_2_r_3 += 1
                                        end
                                        i = phase_stop_14 + 1
                                    end
                                end
                            end
                        end
                        D_lvl_2_q = (D_lvl_q - 1) * D_lvl_2_stop + phase_stop_12
                        D_bm_lvl_q = (1 - 1) * D_bm_lvl_stop + phase_stop_12
                        D_lvl_q_2 = (1 - 1) * D_lvl_stop + phase_stop_12
                        D_lvl_3_val_9 = D_lvl_3_val[D_lvl_2_q]
                        cond_4 = D_lvl_3_val_9 < Inf
                        if cond_4
                            D_bm_lvl_2_r_4 = D_bm_lvl_2_ptr[D_bm_lvl_q]
                            D_bm_lvl_2_r_stop_4 = D_bm_lvl_2_ptr[D_bm_lvl_q + 1]
                            if D_bm_lvl_2_r_4 != 0 && D_bm_lvl_2_r_4 < D_bm_lvl_2_r_stop_4
                                D_bm_lvl_2_i_stop_4 = last(D_bm_lvl_2_srt[D_bm_lvl_2_r_stop_4 - 1])
                            else
                                D_bm_lvl_2_i_stop_4 = 0
                            end
                            phase_stop_18 = min(D_lvl_2_stop, D_bm_lvl_2_i_stop_4)
                            if phase_stop_18 >= 1
                                while D_bm_lvl_2_r_4 + 1 < D_bm_lvl_2_r_stop_4 && last(D_bm_lvl_2_srt[D_bm_lvl_2_r_4]) < 1
                                    D_bm_lvl_2_r_4 += 1
                                end
                                while true
                                    D_bm_lvl_2_i_4 = last(D_bm_lvl_2_srt[D_bm_lvl_2_r_4])
                                    if D_bm_lvl_2_i_4 < phase_stop_18
                                        A_lvl_2_q_4 = (A_lvl_q - 1) * A_lvl_2_stop + D_bm_lvl_2_i_4
                                        D_lvl_2_q_5 = (D_lvl_q_2 - 1) * D_lvl_2_stop + D_bm_lvl_2_i_4
                                        D_lvl_3_val_10 = D_lvl_3_val[D_lvl_2_q_5]
                                        A_lvl_3_val[A_lvl_2_q_4] = min(D_lvl_3_val_9 + D_lvl_3_val_10, A_lvl_3_val[A_lvl_2_q_4])
                                        D_bm_lvl_2_r_4 += 1
                                    else
                                        phase_stop_20 = min(phase_stop_18, D_bm_lvl_2_i_4)
                                        if D_bm_lvl_2_i_4 == phase_stop_20
                                            A_lvl_2_q_4 = (A_lvl_q - 1) * A_lvl_2_stop + phase_stop_20
                                            D_lvl_2_q_5 = (D_lvl_q_2 - 1) * D_lvl_2_stop + phase_stop_20
                                            D_lvl_3_val_11 = D_lvl_3_val[D_lvl_2_q_5]
                                            A_lvl_3_val[A_lvl_2_q_4] = min(A_lvl_3_val[A_lvl_2_q_4], D_lvl_3_val_9 + D_lvl_3_val_11)
                                            D_bm_lvl_2_r_4 += 1
                                        end
                                        break
                                    end
                                end
                            end
                        end
                        active_lvl_2_r += 1
                    else
                        for k_14 = k:phase_stop_12
                            D_lvl_2_q = (D_lvl_q - 1) * D_lvl_2_stop + k_14
                            D_bm_lvl_q = (1 - 1) * D_bm_lvl_stop + k_14
                            active_lvl_q_2 = (1 - 1) * active_lvl_stop + k_14
                            D_lvl_q_2 = (1 - 1) * D_lvl_stop + k_14
                            D_lvl_3_val_12 = D_lvl_3_val[D_lvl_2_q]
                            cond_5 = D_lvl_3_val_12 < Inf
                            if cond_5
                                D_bm_lvl_2_r_5 = D_bm_lvl_2_ptr[D_bm_lvl_q]
                                D_bm_lvl_2_r_stop_5 = D_bm_lvl_2_ptr[D_bm_lvl_q + 1]
                                if D_bm_lvl_2_r_5 != 0 && D_bm_lvl_2_r_5 < D_bm_lvl_2_r_stop_5
                                    D_bm_lvl_2_i_stop_5 = last(D_bm_lvl_2_srt[D_bm_lvl_2_r_stop_5 - 1])
                                else
                                    D_bm_lvl_2_i_stop_5 = 0
                                end
                                active_lvl_2_r_4 = active_lvl_2_ptr[active_lvl_q_2]
                                active_lvl_2_r_stop_4 = active_lvl_2_ptr[active_lvl_q_2 + 1]
                                if active_lvl_2_r_4 != 0 && active_lvl_2_r_4 < active_lvl_2_r_stop_4
                                    active_lvl_2_i_stop_4 = last(active_lvl_2_srt[active_lvl_2_r_stop_4 - 1])
                                else
                                    active_lvl_2_i_stop_4 = 0
                                end
                                phase_stop_22 = min(D_lvl_2_stop, D_bm_lvl_2_i_stop_5, active_lvl_2_i_stop_4)
                                if phase_stop_22 >= 1
                                    i = 1
                                    while D_bm_lvl_2_r_5 + 1 < D_bm_lvl_2_r_stop_5 && last(D_bm_lvl_2_srt[D_bm_lvl_2_r_5]) < 1
                                        D_bm_lvl_2_r_5 += 1
                                    end
                                    while active_lvl_2_r_4 + 1 < active_lvl_2_r_stop_4 && last(active_lvl_2_srt[active_lvl_2_r_4]) < 1
                                        active_lvl_2_r_4 += 1
                                    end
                                    while i <= phase_stop_22
                                        D_bm_lvl_2_i_5 = last(D_bm_lvl_2_srt[D_bm_lvl_2_r_5])
                                        active_lvl_2_i_4 = last(active_lvl_2_srt[active_lvl_2_r_4])
                                        phase_stop_23 = min(active_lvl_2_i_4, phase_stop_22, D_bm_lvl_2_i_5)
                                        if D_bm_lvl_2_i_5 == phase_stop_23 && active_lvl_2_i_4 == phase_stop_23
                                            A_lvl_2_q_5 = (A_lvl_q - 1) * A_lvl_2_stop + phase_stop_23
                                            D_lvl_2_q_6 = (D_lvl_q_2 - 1) * D_lvl_2_stop + phase_stop_23
                                            D_lvl_3_val_13 = D_lvl_3_val[D_lvl_2_q_6]
                                            A_lvl_3_val[A_lvl_2_q_5] = min(D_lvl_3_val_12 + D_lvl_3_val_13, A_lvl_3_val[A_lvl_2_q_5])
                                            D_bm_lvl_2_r_5 += 1
                                            active_lvl_2_r_4 += 1
                                        elseif active_lvl_2_i_4 == phase_stop_23
                                            active_lvl_2_r_4 += 1
                                        elseif D_bm_lvl_2_i_5 == phase_stop_23
                                            D_bm_lvl_2_r_5 += 1
                                        end
                                        i = phase_stop_23 + 1
                                    end
                                end
                            end
                        end
                    end
                    k = phase_stop_12 + 1
                    break
                end
            end
        end
        phase_start_24 = max(1, 1 + active_lvl_2_i_stop)
        if D_bm_lvl_stop >= phase_start_24
            for k_16 = phase_start_24:D_bm_lvl_stop
                D_lvl_2_q = (D_lvl_q - 1) * D_lvl_2_stop + k_16
                D_bm_lvl_q = (1 - 1) * D_bm_lvl_stop + k_16
                active_lvl_q_2 = (1 - 1) * active_lvl_stop + k_16
                D_lvl_q_2 = (1 - 1) * D_lvl_stop + k_16
                D_lvl_3_val_14 = D_lvl_3_val[D_lvl_2_q]
                cond_6 = D_lvl_3_val_14 < Inf
                if cond_6
                    D_bm_lvl_2_r_6 = D_bm_lvl_2_ptr[D_bm_lvl_q]
                    D_bm_lvl_2_r_stop_6 = D_bm_lvl_2_ptr[D_bm_lvl_q + 1]
                    if D_bm_lvl_2_r_6 != 0 && D_bm_lvl_2_r_6 < D_bm_lvl_2_r_stop_6
                        D_bm_lvl_2_i_stop_6 = last(D_bm_lvl_2_srt[D_bm_lvl_2_r_stop_6 - 1])
                    else
                        D_bm_lvl_2_i_stop_6 = 0
                    end
                    active_lvl_2_r_5 = active_lvl_2_ptr[active_lvl_q_2]
                    active_lvl_2_r_stop_5 = active_lvl_2_ptr[active_lvl_q_2 + 1]
                    if active_lvl_2_r_5 != 0 && active_lvl_2_r_5 < active_lvl_2_r_stop_5
                        active_lvl_2_i_stop_5 = last(active_lvl_2_srt[active_lvl_2_r_stop_5 - 1])
                    else
                        active_lvl_2_i_stop_5 = 0
                    end
                    phase_stop_28 = min(D_lvl_2_stop, D_bm_lvl_2_i_stop_6, active_lvl_2_i_stop_5)
                    if phase_stop_28 >= 1
                        i = 1
                        while D_bm_lvl_2_r_6 + 1 < D_bm_lvl_2_r_stop_6 && last(D_bm_lvl_2_srt[D_bm_lvl_2_r_6]) < 1
                            D_bm_lvl_2_r_6 += 1
                        end
                        while active_lvl_2_r_5 + 1 < active_lvl_2_r_stop_5 && last(active_lvl_2_srt[active_lvl_2_r_5]) < 1
                            active_lvl_2_r_5 += 1
                        end
                        while i <= phase_stop_28
                            D_bm_lvl_2_i_6 = last(D_bm_lvl_2_srt[D_bm_lvl_2_r_6])
                            active_lvl_2_i_5 = last(active_lvl_2_srt[active_lvl_2_r_5])
                            phase_stop_29 = min(active_lvl_2_i_5, phase_stop_28, D_bm_lvl_2_i_6)
                            if D_bm_lvl_2_i_6 == phase_stop_29 && active_lvl_2_i_5 == phase_stop_29
                                A_lvl_2_q_6 = (A_lvl_q - 1) * A_lvl_2_stop + phase_stop_29
                                D_lvl_2_q_7 = (D_lvl_q_2 - 1) * D_lvl_2_stop + phase_stop_29
                                D_lvl_3_val_15 = D_lvl_3_val[D_lvl_2_q_7]
                                A_lvl_3_val[A_lvl_2_q_6] = min(D_lvl_3_val_14 + D_lvl_3_val_15, A_lvl_3_val[A_lvl_2_q_6])
                                D_bm_lvl_2_r_6 += 1
                                active_lvl_2_r_5 += 1
                            elseif active_lvl_2_i_5 == phase_stop_29
                                active_lvl_2_r_5 += 1
                            elseif D_bm_lvl_2_i_6 == phase_stop_29
                                D_bm_lvl_2_r_6 += 1
                            end
                            i = phase_stop_29 + 1
                        end
                    end
                end
            end
        end
    end
    result = ()
    resize!(A_lvl_3_val, A_lvl_2_stop * A_lvl_stop)
    result
end