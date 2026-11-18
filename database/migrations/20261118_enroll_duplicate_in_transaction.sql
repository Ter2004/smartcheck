-- 2026-11-18: the 1:N duplicate-face check moves inside the enrollment transaction.
--
-- Before: the server called match_face_templates, then complete_face_enrollment,
-- as two separate RPCs. Two accounts enrolling the same face at the same moment
-- could both pass the check before either was saved (the server now runs several
-- requests at once).
-- After: complete_face_enrollment takes p_dup_threshold, holds a transaction-level
-- advisory lock for the model version (one enrollment is saved at a time), and
-- refuses with 'duplicate_face' when any new template is at or above the threshold
-- against another student's completed enrollment of the same model. The check is
-- exact (no index), the same rule as the Python check that still runs first.
-- p_dup_threshold NULL skips the check (same as the old function).
--
-- Apply in the Supabase SQL editor. Safe to run again.

DROP FUNCTION IF EXISTS public.complete_face_enrollment(uuid, text, uuid, text, text, jsonb);

CREATE OR REPLACE FUNCTION public.complete_face_enrollment(
    p_student_id      uuid,
    p_model_version   text,
    p_consent_id      uuid,
    p_integrity_hash  text,
    p_thumbnail_path  text,
    p_templates       jsonb,
    p_dup_threshold   double precision DEFAULT NULL
) RETURNS uuid LANGUAGE plpgsql SET search_path = public, extensions AS $$
DECLARE
    v_id uuid;
    v_other uuid;
    v_similarity double precision;
BEGIN
    IF jsonb_typeof(p_templates) <> 'array' OR jsonb_array_length(p_templates) = 0 THEN
        RAISE EXCEPTION 'templates_missing' USING ERRCODE = '22023';
    END IF;
    -- One enrollment of this model at a time, until this transaction ends.
    PERFORM pg_advisory_xact_lock(hashtext('complete_face_enrollment:' || p_model_version));
    IF EXISTS (SELECT 1 FROM public.face_enrollments
               WHERE student_id = p_student_id AND status = 'completed') THEN
        RAISE EXCEPTION 'already_enrolled' USING ERRCODE = '23514';
    END IF;
    IF p_dup_threshold IS NOT NULL THEN
        SELECT e.student_id, 1 - (t.embedding <=> (n->'embedding')::text::extensions.vector(512))
          INTO v_other, v_similarity
        FROM jsonb_array_elements(p_templates) AS n
        CROSS JOIN public.face_templates t
        JOIN public.face_enrollments e ON e.id = t.enrollment_id
        WHERE e.status = 'completed'
          AND e.model_version = p_model_version
          AND e.student_id IS DISTINCT FROM p_student_id
          AND 1 - (t.embedding <=> (n->'embedding')::text::extensions.vector(512)) >= p_dup_threshold
        ORDER BY 2 DESC
        LIMIT 1;
        IF v_other IS NOT NULL THEN
            RAISE EXCEPTION 'duplicate_face' USING ERRCODE = '23505',
                DETAIL = format('matched_student=%s similarity=%s', v_other, round(v_similarity::numeric, 4));
        END IF;
    END IF;
    DELETE FROM public.face_enrollments WHERE student_id = p_student_id AND status = 'pending';
    INSERT INTO public.face_enrollments (student_id, model_version, status, consent_id, integrity_hash, thumbnail_path)
    VALUES (p_student_id, p_model_version, 'pending', p_consent_id, p_integrity_hash, p_thumbnail_path)
    RETURNING id INTO v_id;
    INSERT INTO public.face_templates (enrollment_id, embedding, det_score, face_px, yaw_deg, pose)
    SELECT v_id, (t->'embedding')::text::extensions.vector(512),
           (t->>'det_score')::real, (t->>'face_px')::integer, (t->>'yaw_deg')::real, t->>'pose'
    FROM jsonb_array_elements(p_templates) AS t;
    UPDATE public.face_enrollments SET status = 'completed', completed_at = now() WHERE id = v_id;
    RETURN v_id;
END;
$$;

REVOKE ALL ON FUNCTION public.complete_face_enrollment(uuid, text, uuid, text, text, jsonb, double precision)
    FROM PUBLIC, anon, authenticated;
GRANT EXECUTE ON FUNCTION public.complete_face_enrollment(uuid, text, uuid, text, text, jsonb, double precision)
    TO service_role;

-- Verify (expect one row, 7 arguments):
-- SELECT pg_get_function_identity_arguments(oid) FROM pg_proc WHERE proname = 'complete_face_enrollment';
