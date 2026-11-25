// SPDX-License-Identifier: Apache-2.0
/*
 * Biren P2P backend
 *
 * Pins a device VA with biren_p2p_get_pages() and turns the resulting
 * sg_table into BAR bus addresses with biren_p2p_dma_map_pages() (an
 * identity mapping under iommu=pt, so any same-vendor GPU works as the
 * dma peer). Symbols are fetched with __symbol_get, as nvidia-backend.c
 * does, so phxfs has no link-time dependency on biren.ko.
 */

#include <linux/module.h>
#include <linux/slab.h>
#include <linux/pci.h>
#include <linux/scatterlist.h>

#ifdef HAVE_MODULE_MUTEX
extern struct mutex module_mutex;
#endif

#include "phxfs-backend.h"
#include "phxfs.h"       /* phxfs_err / phxfs_info */

/* ------------------------------------------------------------------ */
/* Biren P2P symbols (local typedef, no vendor header)                */
/* ------------------------------------------------------------------ */

typedef int (*biren_p2p_get_pages_fptr)(uint32_t va_space,
		uint64_t virtual_address, uint64_t length,
		void (*free_callback)(void *data), void *data,
		struct sg_table *sg_head, void **mem_context);
typedef int (*biren_p2p_put_pages_fptr)(void *mem_context);
typedef int (*biren_p2p_dma_map_pages_fptr)(struct device *peer,
		struct sg_table *sg_head, void *mem_context);
typedef int (*biren_p2p_dma_unmap_pages_fptr)(struct device *peer,
		struct sg_table *sg_head, void *mem_context);

/* ------------------------------------------------------------------ */
/* Symbol pointers (loaded via __symbol_get)                          */
/* ------------------------------------------------------------------ */

static biren_p2p_get_pages_fptr       biren_p2p_get_pages_p;
static biren_p2p_put_pages_fptr       biren_p2p_put_pages_p;
static biren_p2p_dma_map_pages_fptr   biren_p2p_dma_map_pages_p;
static biren_p2p_dma_unmap_pages_fptr biren_p2p_dma_unmap_pages_p;

/* Biren GPU page is 4 KiB (PAGE_SIZE), not NVIDIA's 64 KiB. */
static const uint64_t biren_page_size = 4096;

/* One Biren GPU, used as the dma_dev for biren_p2p_dma_map_pages(). Held
 * until exit. */
static struct pci_dev *biren_gpu_pdev;

static struct device *biren_get_dma_dev(void)
{
	struct pci_dev *pdev = NULL;

	if (biren_gpu_pdev)
		return &biren_gpu_pdev->dev;

	while ((pdev = pci_get_device(PHXFS_PCI_VENDOR_ID, PCI_ANY_ID, pdev))) {
		/* Biren GPUs report VGA (0x0300) or 3D (0x0302) display class. */
		if ((pdev->class >> 8) == PCI_CLASS_DISPLAY_VGA ||
		    (pdev->class >> 8) == PCI_CLASS_DISPLAY_3D)
			break;
	}
	if (!pdev) {
		phxfs_err("phxfs/biren: no Biren GPU (vendor 0x%04x) found\n",
			  PHXFS_PCI_VENDOR_ID);
		return NULL;
	}
	biren_gpu_pdev = pdev;
	return &pdev->dev;
}

/* ------------------------------------------------------------------ */
/* Backend page-table wrapper                                         */
/* ------------------------------------------------------------------ */

struct biren_pt_wrap {
	void *mem_context;          /* opaque Biren mem_context */
	struct sg_table sgt;        /* filled by get_pages, rewritten by dma_map_pages */
	uint64_t length;            /* pinned length (page-aligned) */
	bool mapped;                /* dma_map_pages has been called */
	void (*free_cb)(void *);    /* Phoenix core force-reclaim callback */
	void *cb_data;
};

/* ------------------------------------------------------------------ */
/* Force-reclaim bridge                                               */
/* ------------------------------------------------------------------ */

/* Forward the driver's reclaim callback to the core, which then frees the
 * wrapper. Everything behind mem_context is already gone, so never touch it
 * here and never call put_pages afterwards. */
static void biren_force_reclaim_cb(void *data)
{
	struct biren_pt_wrap *wrap = data;

	if (!wrap)
		return;
	if (wrap->free_cb)
		wrap->free_cb(wrap->cb_data);
}

/* ------------------------------------------------------------------ */
/* Symbol loading                                                     */
/* ------------------------------------------------------------------ */

static void biren_put_symbols(void)
{
	if (biren_p2p_dma_unmap_pages_p) __symbol_put("biren_p2p_dma_unmap_pages");
	if (biren_p2p_get_pages_p)       __symbol_put("biren_p2p_get_pages");
	if (biren_p2p_put_pages_p)       __symbol_put("biren_p2p_put_pages");
	if (biren_p2p_dma_map_pages_p)  __symbol_put("biren_p2p_dma_map_pages");

	biren_p2p_dma_unmap_pages_p = NULL;
	biren_p2p_get_pages_p        = NULL;
	biren_p2p_put_pages_p        = NULL;
	biren_p2p_dma_map_pages_p    = NULL;
}

static int biren_load_symbols(void)
{
#ifdef HAVE_MODULE_MUTEX
	mutex_lock(&module_mutex);
#endif
	biren_p2p_get_pages_p = __symbol_get("biren_p2p_get_pages");
	if (!biren_p2p_get_pages_p) goto err;

	biren_p2p_put_pages_p = __symbol_get("biren_p2p_put_pages");
	if (!biren_p2p_put_pages_p) goto err;

	biren_p2p_dma_map_pages_p = __symbol_get("biren_p2p_dma_map_pages");
	if (!biren_p2p_dma_map_pages_p) goto err;

	biren_p2p_dma_unmap_pages_p = __symbol_get("biren_p2p_dma_unmap_pages");
	if (!biren_p2p_dma_unmap_pages_p) goto err;

#ifdef HAVE_MODULE_MUTEX
	mutex_unlock(&module_mutex);
#endif
	return 0;

err:
#ifdef HAVE_MODULE_MUTEX
	mutex_unlock(&module_mutex);
#endif
	biren_put_symbols();
	phxfs_err("phxfs/biren: failed to load biren_p2p symbols (is biren.ko loaded?)\n");
	return -ENOSYS;
}

/* ------------------------------------------------------------------ */
/* phxfs_p2p_ops implementation                                       */
/* ------------------------------------------------------------------ */

static int biren_init(void)
{
	int ret = biren_load_symbols();
	if (ret)
		phxfs_err("phxfs/biren: failed to load biren_p2p symbols\n");
	return ret;
}

static void biren_exit(void)
{
	if (biren_gpu_pdev) {
		pci_dev_put(biren_gpu_pdev);
		biren_gpu_pdev = NULL;
	}
	biren_put_symbols();
}

static int biren_get_pages(uint64_t vaddr, uint64_t length,
			  struct phxfs_page_table **pt,
			  void (*free_cb)(void *), void *data)
{
	struct phxfs_page_table *h;
	struct biren_pt_wrap *wrap;
	int err;

	*pt = NULL;

	h = kzalloc(sizeof(*h), GFP_KERNEL);
	wrap = kzalloc(sizeof(*wrap), GFP_KERNEL);
	if (!h || !wrap) {
		kfree(h);
		kfree(wrap);
		return -ENOMEM;
	}

	wrap->free_cb  = free_cb;
	wrap->cb_data  = data;
	wrap->length   = length;
	wrap->mapped   = false;

	/* biren_p2p_get_pages currently ignores free_callback/data (see
	 * br_peerdirect.c), so biren_force_reclaim_cb never fires today. Only
	 * force-reclaim (process crash, GECC, OOM) is unprotected until the KMD
	 * registers and calls the callback. */
	err = biren_p2p_get_pages_p(0, vaddr, length, biren_force_reclaim_cb,
				    wrap, &wrap->sgt, &wrap->mem_context);
	if (err) {
		phxfs_err("phxfs/biren: get_pages(0x%llx, %llu) failed: %d\n",
			  (unsigned long long)vaddr,
			  (unsigned long long)length, err);
		kfree(wrap);
		kfree(h);
		return err;
	}

	h->priv = wrap;
	*pt = h;
	return 0;
}

static void biren_put_pages(uint64_t vaddr, struct phxfs_page_table *pt)
{
	struct biren_pt_wrap *wrap = pt->priv;
	struct device *peer;

	if (!wrap)
		goto out;

	peer = biren_get_dma_dev();
	if (wrap->mapped && peer) {
		/* Undo the dma_map_pages from get_phys_addrs. */
		biren_p2p_dma_unmap_pages_p(peer, &wrap->sgt, wrap->mem_context);
		wrap->mapped = false;
	}
	if (wrap->mem_context)
		biren_p2p_put_pages_p(wrap->mem_context);
	kfree(wrap);

out:
	kfree(pt);
}

static uint32_t biren_get_n_pages(struct phxfs_page_table *pt)
{
	struct biren_pt_wrap *wrap = pt->priv;

	if (!wrap)
		return 0;
	/* length is page-aligned, so this is exact. Not sgt.nents: those are
	 * variable-size segments (2 MiB to 32 MiB), not 4 KiB pages. */
	return (uint32_t)(wrap->length / biren_page_size);
}

/* Flatten the mapped sg_table into one BAR bus address per 4 KiB page.
 * Same fail-fast checks as amd-backend.c: aligned segments, no residual, and
 * an exact page count. BAR containment is the core's job, not ours. */
static int biren_get_phys_addrs(struct phxfs_page_table *pt,
			       uint64_t *addrs, uint32_t n_addrs)
{
	struct biren_pt_wrap *wrap = pt->priv;
	struct device *peer;
	struct scatterlist *sg;
	uint32_t idx = 0;
	int i, err;

	if (!wrap || !addrs)
		return -EINVAL;

	if (n_addrs != wrap->length / biren_page_size) {
		phxfs_err("phxfs/biren: page count mismatch: asked %u, have %llu\n",
			  n_addrs, (unsigned long long)(wrap->length / biren_page_size));
		return -EINVAL;
	}

	peer = biren_get_dma_dev();
	if (!peer)
		return -ENODEV;

	/* Map once per pin; get_phys_addrs is idempotent. */
	if (wrap->mapped)
		goto flatten;

	err = biren_p2p_dma_map_pages_p(peer, &wrap->sgt, wrap->mem_context);
	if (err) {
		phxfs_err("phxfs/biren: dma_map_pages failed: %d\n", err);
		return err;
	}
	wrap->mapped = true;

flatten:
	for_each_sg(wrap->sgt.sgl, sg, wrap->sgt.nents, i) {
		uint64_t addr = sg_dma_address(sg);
		uint64_t len  = sg_dma_len(sg);

		if (addr & (biren_page_size - 1)) {
			phxfs_err("phxfs/biren: sg entry %d addr 0x%llx not page-aligned\n",
				  i, (unsigned long long)addr);
			return -EINVAL;
		}
		while (len >= biren_page_size && idx < n_addrs) {
			addrs[idx++] = addr;
			addr += biren_page_size;
			len  -= biren_page_size;
		}
		if (len > 0 && idx < n_addrs) {
			phxfs_err("phxfs/biren: sg entry %d has %llu-byte non-page residual\n",
				  i, (unsigned long long)len);
			return -EINVAL;
		}
		if (idx >= n_addrs)
			break;
	}
	if (idx != n_addrs) {
		phxfs_err("phxfs/biren: page count mismatch: got %u, expected %u\n",
			  idx, n_addrs);
		return -EINVAL;
	}
	return 0;
}

static void biren_free_page_table(struct phxfs_page_table *pt)
{
	struct biren_pt_wrap *wrap = pt->priv;

	/* Force-reclaim path: the driver already released mem_context, so do not
	 * call put_pages (double free) and do not deref it. Only free our heap. */
	kfree(wrap);
	kfree(pt);
}

static struct phxfs_p2p_ops biren_p2p_ops = {
	.name            = "biren",
	.init            = biren_init,
	.exit            = biren_exit,
	.get_pages       = biren_get_pages,
	.put_pages       = biren_put_pages,
	.get_n_pages     = biren_get_n_pages,
	.get_phys_addrs  = biren_get_phys_addrs,
	.free_page_table = biren_free_page_table,
	.page_size       = biren_page_size,
};

int biren_backend_register(void)
{
	int ret = biren_init();
	if (ret)
		return ret;
	return phxfs_p2p_register_backend(&biren_p2p_ops);
}
